from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np

try:
    import mujoco
    import mujoco.viewer
except ModuleNotFoundError:  # pragma: no cover - optional dependency for visualization
    mujoco = None


BOX_HALF_SIZES = np.array([0.05, 0.03, 0.04], dtype=float)
BOX_POSITION = np.array([0.0, 0.0, 0.15], dtype=float)
BOX_YAW_DEG = 30.0

HAND_DEPTH = 0.06
HAND_OPENING = 0.11
FINGER_THICKNESS = 0.01
HAND_HEIGHT = 0.02
PALM_THICKNESS = 0.01

DEFAULT_PHI_DEG = (-30.0, -15.0, 0.0, 15.0, 30.0)
DEFAULT_X_OFFSETS = (-0.02, -0.01, 0.0, 0.01, 0.02)
DEFAULT_APPROACH_SAMPLES = 20


@dataclass(frozen=True)
class CloudPoint:
    point: np.ndarray
    normal: np.ndarray
    principal_dir: np.ndarray


@dataclass(frozen=True)
class HandHypothesis:
    center: np.ndarray
    approach_axis: np.ndarray
    closing_axis: np.ndarray
    lateral_axis: np.ndarray
    quaternion_wxyz: np.ndarray
    closing_region_points: tuple[int, ...]
    left_point_indices: tuple[int, ...]
    right_point_indices: tuple[int, ...]
    source_index: int
    phi_deg: float
    x_offset: float


def rotation_matrix_z(theta_rad: float) -> np.ndarray:
    cos_theta = math.cos(theta_rad)
    sin_theta = math.sin(theta_rad)
    return np.array(
        [
            [cos_theta, -sin_theta, 0.0],
            [sin_theta, cos_theta, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm < 1e-9:
        raise ValueError("Cannot normalize a near-zero vector.")
    return vector / norm


def rotation_about_axis(axis: np.ndarray, theta_rad: float) -> np.ndarray:
    axis = normalize(axis)
    kx, ky, kz = axis
    k = np.array(
        [
            [0.0, -kz, ky],
            [kz, 0.0, -kx],
            [-ky, kx, 0.0],
        ]
    )
    identity = np.eye(3)
    return identity + math.sin(theta_rad) * k + (1.0 - math.cos(theta_rad)) * (k @ k)


def rotation_matrix_to_quaternion_wxyz(rotation: np.ndarray) -> np.ndarray:
    trace = np.trace(rotation)
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (rotation[2, 1] - rotation[1, 2]) / s
        qy = (rotation[0, 2] - rotation[2, 0]) / s
        qz = (rotation[1, 0] - rotation[0, 1]) / s
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        s = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
        qw = (rotation[2, 1] - rotation[1, 2]) / s
        qx = 0.25 * s
        qy = (rotation[0, 1] + rotation[1, 0]) / s
        qz = (rotation[0, 2] + rotation[2, 0]) / s
    elif rotation[1, 1] > rotation[2, 2]:
        s = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
        qw = (rotation[0, 2] - rotation[2, 0]) / s
        qx = (rotation[0, 1] + rotation[1, 0]) / s
        qy = 0.25 * s
        qz = (rotation[1, 2] + rotation[2, 1]) / s
    else:
        s = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
        qw = (rotation[1, 0] - rotation[0, 1]) / s
        qx = (rotation[0, 2] + rotation[2, 0]) / s
        qy = (rotation[1, 2] + rotation[2, 1]) / s
        qz = 0.25 * s

    quaternion = np.array([qw, qx, qy, qz], dtype=float)
    return quaternion / np.linalg.norm(quaternion)


def orthonormal_frame(
    approach_axis: np.ndarray, closing_axis: np.ndarray
) -> np.ndarray:
    approach_axis = normalize(approach_axis)
    closing_axis = normalize(
        closing_axis - np.dot(closing_axis, approach_axis) * approach_axis
    )
    lateral_axis = normalize(np.cross(approach_axis, closing_axis))
    closing_axis = normalize(np.cross(lateral_axis, approach_axis))
    return np.column_stack((approach_axis, closing_axis, lateral_axis))


def box_face_frame_local(
    face_axis: int, face_sign: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    normal = np.zeros(3, dtype=float)
    normal[face_axis] = face_sign

    tangent_candidates = [axis for axis in range(3) if axis != face_axis]
    tangent_a = np.zeros(3, dtype=float)
    tangent_a[tangent_candidates[0]] = 1.0
    tangent_b = np.zeros(3, dtype=float)
    tangent_b[tangent_candidates[1]] = 1.0
    return normal, tangent_a, tangent_b


def sample_box_point_cloud(
    half_sizes: np.ndarray,
    box_position: np.ndarray,
    box_rotation: np.ndarray,
    points_per_face: int,
    rng: np.random.Generator,
) -> list[CloudPoint]:
    cloud: list[CloudPoint] = []
    face_specs = (
        (0, 1.0),
        (0, -1.0),
        (1, 1.0),
        (1, -1.0),
        (2, 1.0),
        (2, -1.0),
    )

    for face_axis, face_sign in face_specs:
        normal_local, principal_local, secondary_local = box_face_frame_local(
            face_axis, face_sign
        )
        planar_axes = np.flatnonzero(np.abs(secondary_local + principal_local))
        for _ in range(points_per_face):
            local_point = np.zeros(3, dtype=float)
            local_point[face_axis] = face_sign * half_sizes[face_axis]
            local_point[planar_axes[0]] = rng.uniform(
                -half_sizes[planar_axes[0]], half_sizes[planar_axes[0]]
            )
            local_point[planar_axes[1]] = rng.uniform(
                -half_sizes[planar_axes[1]], half_sizes[planar_axes[1]]
            )

            cloud.append(
                CloudPoint(
                    point=box_position + box_rotation @ local_point,
                    normal=box_rotation @ normal_local,
                    principal_dir=box_rotation @ principal_local,
                )
            )
    return cloud


def transform_points_to_hand_frame(
    points_world: np.ndarray,
    center_world: np.ndarray,
    rotation_world_from_hand: np.ndarray,
) -> np.ndarray:
    return (points_world - center_world) @ rotation_world_from_hand


def closing_region_mask(points_hand: np.ndarray) -> np.ndarray:
    return (
        (np.abs(points_hand[:, 0]) <= HAND_DEPTH * 0.5)
        & (np.abs(points_hand[:, 1]) <= HAND_OPENING * 0.5)
        & (np.abs(points_hand[:, 2]) <= HAND_HEIGHT * 0.5)
    )


def finger_or_palm_collision_mask(points_hand: np.ndarray) -> np.ndarray:
    in_x = np.abs(points_hand[:, 0]) <= HAND_DEPTH * 0.5
    in_z = np.abs(points_hand[:, 2]) <= HAND_HEIGHT * 0.5
    in_left_finger = (
        in_x
        & in_z
        & (points_hand[:, 1] >= HAND_OPENING * 0.5)
        & (points_hand[:, 1] <= HAND_OPENING * 0.5 + FINGER_THICKNESS)
    )
    in_right_finger = (
        in_x
        & in_z
        & (points_hand[:, 1] <= -HAND_OPENING * 0.5)
        & (points_hand[:, 1] >= -HAND_OPENING * 0.5 - FINGER_THICKNESS)
    )
    in_palm = (
        (points_hand[:, 0] >= -HAND_DEPTH * 0.5 - PALM_THICKNESS)
        & (points_hand[:, 0] <= -HAND_DEPTH * 0.5)
        & (np.abs(points_hand[:, 1]) <= HAND_OPENING * 0.5 + FINGER_THICKNESS)
        & in_z
    )
    return in_left_finger | in_right_finger | in_palm


def build_hand_rotation(cloud_point: CloudPoint, phi_deg: float) -> np.ndarray:
    lateral_axis = normalize(cloud_point.principal_dir)
    base_approach = normalize(-cloud_point.normal)
    base_closing = normalize(np.cross(lateral_axis, base_approach))
    rotation = rotation_about_axis(lateral_axis, math.radians(phi_deg))
    approach_axis = normalize(rotation @ base_approach)
    closing_axis = normalize(rotation @ base_closing)
    return orthonormal_frame(approach_axis, closing_axis)


def push_hand_until_collision_free(
    seed_point: CloudPoint,
    rotation_world_from_hand: np.ndarray,
    x_offset: float,
    cloud_positions: np.ndarray,
) -> np.ndarray | None:
    approach_axis = rotation_world_from_hand[:, 0]
    closing_axis = rotation_world_from_hand[:, 1]
    center_base = seed_point.point + x_offset * closing_axis

    for offset in np.linspace(-0.03, 0.05, DEFAULT_APPROACH_SAMPLES):
        center = center_base + offset * approach_axis
        points_hand = transform_points_to_hand_frame(
            cloud_positions, center, rotation_world_from_hand
        )
        if np.any(finger_or_palm_collision_mask(points_hand)):
            continue
        if np.any(closing_region_mask(points_hand)):
            return center
    return None


def classify_near_antipodal(
    points_hand: np.ndarray,
    normals_hand: np.ndarray,
    min_points_per_side: int,
    normal_angle_deg: float,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None:
    inside = np.flatnonzero(closing_region_mask(points_hand))
    if inside.size == 0:
        return None

    cos_threshold = math.cos(math.radians(normal_angle_deg))
    inside_points = points_hand[inside]
    inside_normals = normals_hand[inside]

    left_mask = (inside_points[:, 1] >= 0.0) & (inside_normals[:, 1] >= cos_threshold)
    right_mask = (inside_points[:, 1] <= 0.0) & (inside_normals[:, 1] <= -cos_threshold)

    left_indices = inside[left_mask]
    right_indices = inside[right_mask]
    if (
        left_indices.size < min_points_per_side
        or right_indices.size < min_points_per_side
    ):
        return None

    return (
        tuple(int(index) for index in inside),
        tuple(int(index) for index in left_indices),
        tuple(int(index) for index in right_indices),
    )


def sample_hand_hypotheses(
    cloud: list[CloudPoint],
    rng: np.random.Generator,
    num_seed_samples: int,
    phi_values_deg: Iterable[float],
    x_offsets: Iterable[float],
    min_points_per_side: int,
    normal_angle_deg: float,
) -> tuple[list[HandHypothesis], list[HandHypothesis], list[CloudPoint]]:
    cloud_positions = np.array([point.point for point in cloud], dtype=float)
    cloud_normals = np.array([point.normal for point in cloud], dtype=float)
    seed_indices = rng.choice(
        len(cloud), size=min(num_seed_samples, len(cloud)), replace=False
    )

    sampled: list[HandHypothesis] = []
    accepted: list[HandHypothesis] = []
    for seed_index in seed_indices:
        seed_point = cloud[int(seed_index)]
        for phi_deg in phi_values_deg:
            rotation_world_from_hand = build_hand_rotation(seed_point, phi_deg)
            for x_offset in x_offsets:
                center = push_hand_until_collision_free(
                    seed_point=seed_point,
                    rotation_world_from_hand=rotation_world_from_hand,
                    x_offset=x_offset,
                    cloud_positions=cloud_positions,
                )
                if center is None:
                    continue

                points_hand = transform_points_to_hand_frame(
                    cloud_positions, center, rotation_world_from_hand
                )
                normals_hand = cloud_normals @ rotation_world_from_hand
                raw_hand = HandHypothesis(
                    center=center,
                    approach_axis=rotation_world_from_hand[:, 0],
                    closing_axis=rotation_world_from_hand[:, 1],
                    lateral_axis=rotation_world_from_hand[:, 2],
                    quaternion_wxyz=rotation_matrix_to_quaternion_wxyz(
                        rotation_world_from_hand
                    ),
                    closing_region_points=tuple(
                        int(index)
                        for index in np.flatnonzero(closing_region_mask(points_hand))
                    ),
                    left_point_indices=(),
                    right_point_indices=(),
                    source_index=int(seed_index),
                    phi_deg=float(phi_deg),
                    x_offset=float(x_offset),
                )
                sampled.append(raw_hand)

                support = classify_near_antipodal(
                    points_hand=points_hand,
                    normals_hand=normals_hand,
                    min_points_per_side=min_points_per_side,
                    normal_angle_deg=normal_angle_deg,
                )
                if support is None:
                    continue

                inside_indices, left_indices, right_indices = support
                accepted.append(
                    HandHypothesis(
                        center=center,
                        approach_axis=rotation_world_from_hand[:, 0],
                        closing_axis=rotation_world_from_hand[:, 1],
                        lateral_axis=rotation_world_from_hand[:, 2],
                        quaternion_wxyz=rotation_matrix_to_quaternion_wxyz(
                            rotation_world_from_hand
                        ),
                        closing_region_points=inside_indices,
                        left_point_indices=left_indices,
                        right_point_indices=right_indices,
                        source_index=int(seed_index),
                        phi_deg=float(phi_deg),
                        x_offset=float(x_offset),
                    )
                )

    return (
        deduplicate_hands(sampled),
        deduplicate_hands(accepted),
        [cloud[int(index)] for index in seed_indices],
    )


def deduplicate_hands(hands: Iterable[HandHypothesis]) -> list[HandHypothesis]:
    unique: list[HandHypothesis] = []
    for hand in hands:
        duplicate = any(
            np.linalg.norm(existing.center - hand.center) < 0.015
            and abs(np.dot(existing.closing_axis, hand.closing_axis)) > 0.97
            and abs(np.dot(existing.approach_axis, hand.approach_axis)) > 0.97
            for existing in unique
        )
        if not duplicate:
            unique.append(hand)
    return unique


def format_vec(values: np.ndarray) -> str:
    return " ".join(f"{value:.6f}" for value in values)


def box_geom_xml() -> str:
    return f"""
    <body name="object_box" pos="{format_vec(BOX_POSITION)}" euler="0 0 {BOX_YAW_DEG:.1f}">
      <freejoint name="object_box_joint"/>
      <geom name="object_box_geom"
            type="box"
            size="{format_vec(BOX_HALF_SIZES)}"
            rgba="0.85 0.4 0.2 1"
            mass="0.1"/>
    </body>"""


def sample_site_xml(cloud: Iterable[CloudPoint], limit: int) -> str:
    blocks: list[str] = []
    for index, cloud_point in enumerate(list(cloud)[:limit]):
        blocks.append(
            f"""
    <site name="sample_{index}" type="sphere" pos="{format_vec(cloud_point.point)}"
          size="0.0018" rgba="1 1 0 1"/>"""
        )
    return "\n".join(blocks)


def normal_geom_xml(
    cloud: Iterable[CloudPoint], limit: int, scale: float = 0.015
) -> str:
    blocks: list[str] = []
    for index, cloud_point in enumerate(list(cloud)[:limit]):
        midpoint = cloud_point.point + 0.5 * scale * cloud_point.normal
        fromto = np.concatenate(
            (cloud_point.point, cloud_point.point + scale * cloud_point.normal)
        )
        blocks.append(
            f"""
    <geom name="normal_{index}" type="capsule" fromto="{format_vec(fromto)}"
          size="0.0008" rgba="0.95 0.9 0.2 0.7"/>"""
        )
        blocks.append(
            f"""
    <site name="normal_tip_{index}" type="sphere" pos="{format_vec(midpoint)}"
          size="0.0012" rgba="0.95 0.9 0.2 0.7"/>"""
        )
    return "\n".join(blocks)


# visualization for hands
def hand_visual_xml(hands: Iterable[HandHypothesis], rgba: str, limit: int) -> str:
    blocks: list[str] = []
    for index, hand in enumerate(list(hands)[:limit]):
        quat = format_vec(hand.quaternion_wxyz)
        center = format_vec(hand.center)
        blocks.append(
            f"""
    <body name="hand_{index}" pos="{center}" quat="{quat}">
      <geom name="hand_{index}_left_finger" type="box"
            pos="0 {0.5 * (HAND_OPENING + FINGER_THICKNESS):.6f} 0"
            size="{HAND_DEPTH * 0.5:.6f} {FINGER_THICKNESS * 0.5:.6f} {HAND_HEIGHT * 0.5:.6f}"
            rgba="{rgba}"/>
      <geom name="hand_{index}_right_finger" type="box"
            pos="0 {-0.5 * (HAND_OPENING + FINGER_THICKNESS):.6f} 0"
            size="{HAND_DEPTH * 0.5:.6f} {FINGER_THICKNESS * 0.5:.6f} {HAND_HEIGHT * 0.5:.6f}"
            rgba="{rgba}"/>
      <geom name="hand_{index}_palm" type="box"
            pos="{-0.5 * (HAND_DEPTH + PALM_THICKNESS):.6f} 0 0"
            size="{PALM_THICKNESS * 0.5:.6f} {0.5 * (HAND_OPENING + FINGER_THICKNESS):.6f} {HAND_HEIGHT * 0.5:.6f}"
            rgba="0.15 0.15 0.15 0.28"/>
    </body>"""
        )
    return "\n".join(blocks)


def support_point_xml(
    cloud: list[CloudPoint], hands: Iterable[HandHypothesis], limit: int
) -> str:
    blocks: list[str] = []
    for hand_index, hand in enumerate(list(hands)[:limit]):
        for local_index, point_index in enumerate(hand.left_point_indices[:6]):
            blocks.append(
                f"""
    <site name="hand_{hand_index}_left_support_{local_index}" type="sphere"
          pos="{format_vec(cloud[point_index].point)}" size="0.0021" rgba="0.1 1 0.2 1"/>"""
            )
        for local_index, point_index in enumerate(hand.right_point_indices[:6]):
            blocks.append(
                f"""
    <site name="hand_{hand_index}_right_support_{local_index}" type="sphere"
          pos="{format_vec(cloud[point_index].point)}" size="0.0021" rgba="0.1 1 0.2 1"/>"""
            )
    return "\n".join(blocks)


def build_scene_xml(
    cloud: list[CloudPoint],
    seed_points: list[CloudPoint],
    sampled_hands: list[HandHypothesis],
    accepted_hands: list[HandHypothesis],
    stage: str,
    max_visuals: int,
) -> str:
    sample_xml = sample_site_xml(
        seed_points if stage != "samples" else cloud, limit=max_visuals
    )
    normal_xml = (
        normal_geom_xml(seed_points if stage != "samples" else cloud, limit=max_visuals)
        if stage in {"normals", "all"}
        else ""
    )
    hand_xml = ""
    if stage == "hypotheses":
        hand_xml = hand_visual_xml(
            sampled_hands, rgba="0.9 0.45 0.1 0.18", limit=max_visuals
        )
    elif stage == "final":
        hand_xml = hand_visual_xml(
            accepted_hands, rgba="0.1 0.7 0.95 0.32", limit=max_visuals
        )
    elif stage == "all":
        hand_xml = (
            hand_visual_xml(sampled_hands, rgba="0.9 0.45 0.1 0.10", limit=max_visuals)
            + "\n"
            + hand_visual_xml(
                accepted_hands, rgba="0.1 0.7 0.95 0.32", limit=max_visuals
            )
        )
    support_xml = (
        support_point_xml(cloud, accepted_hands, limit=max_visuals)
        if stage in {"final", "all"}
        else ""
    )

    return f"""
<mujoco model="paper_like_box_grasps">
  <option gravity="0 0 -9.81"/>
  <visual>
    <headlight ambient=".5 .5 .5" diffuse=".7 .7 .7"/>
  </visual>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.35 0.35 0.35 1"/>
    {box_geom_xml()}
    {sample_xml}
    {normal_xml}
    {hand_xml}
    {support_xml}
  </worldbody>
</mujoco>
"""


def launch_viewer(xml_string: str) -> None:
    if mujoco is None:
        raise ModuleNotFoundError(
            "Visualization requires the 'mujoco' Python package, which is not installed."
        )

    model = mujoco.MjModel.from_xml_string(xml_string)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            viewer.sync()


def print_summary(
    cloud: list[CloudPoint],
    seed_points: list[CloudPoint],
    sampled_hands: list[HandHypothesis],
    accepted_hands: list[HandHypothesis],
    limit: int,
) -> None:
    print(f"point cloud samples: {len(cloud)}")
    print(f"seed samples: {len(seed_points)}")
    print(f"sampled collision-free hands: {len(sampled_hands)}")
    print(f"accepted near-antipodal hands: {len(accepted_hands)}")
    for index, hand in enumerate(accepted_hands[:limit]):
        print(
            f"hand_{index}: center={np.round(hand.center, 4).tolist()}, "
            f"phi={hand.phi_deg:.1f}, x_offset={hand.x_offset:.3f}, "
            f"closing_points={len(hand.closing_region_points)}, "
            f"left_support={len(hand.left_point_indices)}, "
            f"right_support={len(hand.right_point_indices)}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample paper-inspired parallel-jaw grasp hypotheses on a single box."
    )
    parser.add_argument("--points-per-face", type=int, default=400)
    parser.add_argument("--seed-samples", type=int, default=120)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-grasps", type=int, default=12)
    parser.add_argument("--min-points-per-side", type=int, default=6)
    parser.add_argument("--normal-angle-deg", type=float, default=20.0)
    parser.add_argument(
        "--stage",
        choices=("samples", "normals", "hypotheses", "final", "all"),
        default="final",
    )
    parser.add_argument("--max-visuals", type=int, default=80)
    parser.add_argument("--print-xml", action="store_true")
    parser.add_argument("--viewer", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    box_rotation = rotation_matrix_z(math.radians(BOX_YAW_DEG))
    cloud = sample_box_point_cloud(
        half_sizes=BOX_HALF_SIZES,
        box_position=BOX_POSITION,
        box_rotation=box_rotation,
        points_per_face=args.points_per_face,
        rng=rng,
    )
    sampled_hands, accepted_hands, seed_points = sample_hand_hypotheses(
        cloud=cloud,
        rng=rng,
        num_seed_samples=args.seed_samples,
        phi_values_deg=DEFAULT_PHI_DEG,
        x_offsets=DEFAULT_X_OFFSETS,
        min_points_per_side=args.min_points_per_side,
        normal_angle_deg=args.normal_angle_deg,
    )
    accepted_hands = accepted_hands[: args.max_grasps]

    print_summary(
        cloud,
        seed_points,
        sampled_hands,
        accepted_hands,
        limit=min(5, len(accepted_hands)),
    )
    xml_string = build_scene_xml(
        cloud=cloud,
        seed_points=seed_points,
        sampled_hands=sampled_hands,
        accepted_hands=accepted_hands,
        stage=args.stage,
        max_visuals=args.max_visuals,
    )

    if args.print_xml:
        print(xml_string)

    if args.viewer:
        launch_viewer(xml_string)


if __name__ == "__main__":
    main()
