from __future__ import annotations

import mujoco
import numpy as np

SCENE_XML = """
<mujoco model="intro_scene">

  <option gravity="0 0 -9.81"/>

  <visual>
    <headlight ambient=".4 .4 .4" diffuse=".7 .7 .7"/>
  </visual>

  <worldbody>

    <!-- Ground plane -->
    <geom name="floor"
          type="plane" size="2 2 0.1"
          rgba="0.4 0.4 0.4 1"/>

    <!-- A freely floating box -->
    <body name="box" pos="0.0 0.0 0.15" euler="0 0 30">
      <freejoint name="box_joint"/>
      <geom name="box_geom"
            type="box" size="0.05 0.03 0.04"
            rgba="0.85 0.4 0.2 1"
            mass="0.1"/>
      <!-- Site at the box centre — we will read its pose in Step 3 -->
      <site name="box_centre"
            type="sphere" size="0.008"
            rgba="1 1 0 1"/>
    </body>

    <!-- A sphere -->
    <body name="sphere" pos="0.2 0.1 0.08">
      <freejoint name="sphere_joint"/>
      <geom name="sphere_geom"
            type="sphere" size="0.04"
            rgba="0.2 0.5 0.9 1"
            mass="0.1"/>
      <site name="sphere_centre"
            type="sphere" size="0.008"
            rgba="0 1 0 1"/>
    </body>

    <!-- A cylinder -->
    <body name="cylinder" pos="-0.2 0.0 0.1">
      <freejoint name="cyl_joint"/>
      <geom name="cyl_geom"
            type="cylinder" size="0.03 0.05"
            rgba="0.3 0.8 0.3 1"
            mass="0.1"/>
      <site name="cyl_top"
            pos="0 0 0.05"
            type="sphere" size="0.008"
            rgba="1 0 1 1"/>
    </body>

  </worldbody>
</mujoco>
"""

MODEL_PATH = "mujoco_menagerie/franka_emika_panda/scene.xml"


def quat_from_xmat(xmat) -> list[float]:
    quat = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(quat, xmat)
    return [float(value) for value in quat]


def print_pose_section(
    title: str, count: int, obj_type, positions, quaternions=None, matrices=None
) -> None:
    print(f"{title}:")
    if count == 0:
        print("  none")
        return

    for obj_id in range(count):
        name = (
            mujoco.mj_id2name(model, obj_type, obj_id)
            or f"{title[:-1].lower()}_{obj_id}"
        )
        position = [float(value) for value in positions[obj_id]]
        if quaternions is not None:
            quaternion = [float(value) for value in quaternions[obj_id]]
        else:
            quaternion = quat_from_xmat(matrices[obj_id])
        print(f"  {name}: pos={position}, quat={quaternion}")


model = mujoco.MjModel.from_xml_string(SCENE_XML)


def main() -> None:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    print_pose_section(
        "Bodies",
        model.nbody,
        mujoco.mjtObj.mjOBJ_BODY,
        data.xpos,
        quaternions=data.xquat,
    )
    print_pose_section(
        "Geoms",
        model.ngeom,
        mujoco.mjtObj.mjOBJ_GEOM,
        data.geom_xpos,
        matrices=data.geom_xmat,
    )
    print_pose_section(
        "Sites",
        model.nsite,
        mujoco.mjtObj.mjOBJ_SITE,
        data.site_xpos,
        matrices=data.site_xmat,
    )


if __name__ == "__main__":
    main()
