import time

import mujoco
import mujoco.viewer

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


def main():
    # model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    model = mujoco.MjModel.from_xml_string(SCENE_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            mujoco.mj_step(model, data)
            viewer.sync()

            sleep_time = model.opt.timestep - (time.time() - step_start)
            if sleep_time > 0:
                time.sleep(sleep_time)


if __name__ == "__main__":
    main()
