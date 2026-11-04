"""Team-only visual clone definitions referencing read-only official assets."""

from html import escape


MODEL_SPECS = {
    "prius_hybrid": ("model://prius_hybrid/meshes/Hybrid.obj", (0.01, 0.01, 0.01), (0, 0, 0, 0, 0, 0)),
    "car_lexus": ("model://car_lexus/meshes/Lexus.dae", (1, 1, 1), (0, 0, 0, 0, 0, 0)),
    "car_opel": ("model://car_opel/meshes/opel.dae", (1, 1, 1), (0, 0, 0, 0, 0, 0)),
    "person_white": ("model://person_standing/meshes/standing_zhihang_white.dae", (1, 1, 1), (0, 0, 0.02, 0.04, 0, 0)),
    "prius_hybrid_camo": ("model://prius_hybrid_camo/meshes/Hybrid.obj", (0.01, 0.01, 0.01), (0, 0, 0, 0, 0, 0)),
    "fire_truck": ("model://fire_truck/meshes/fire_truck.obj", (0.1, 0.1, 0.1), (0, 0, 0, 0, 0, 0)),
    "suv_camo": ("model://suv_camo/meshes/suv.obj", (0.06, 0.06, 0.06), (0, 0, 0, 0, 0, -1.57079632679)),
    "person_red": ("model://person_standing/meshes/standing_zhihang_red.dae", (1, 1, 1), (0, 0, 0.02, 0.04, 0, 0)),
    "person_yellow": ("model://person_standing/meshes/standing_zhihang_yellow.dae", (1, 1, 1), (0, 0, 0.02, 0.04, 0, 0)),
    "suv": ("model://suv/meshes/suv.obj", (0.06, 0.06, 0.06), (0, 0, 0, 0, 0, -1.57079632679)),
    "ambulance": ("model://ambulance/meshes/ambulance.obj", (0.0254, 0.0254, 0.0254), (0, 0, 0, 0, 0, 0)),
    "fire_truck_negative": ("model://fire_truck/meshes/fire_truck.obj", (0.1, 0.1, 0.1), (0, 0, 0, 0, 0, 0)),
}


def clone_sdf(model_name: str, visual_type: str) -> str:
    uri, scale, pose = MODEL_SPECS[visual_type]
    scale_text = " ".join(str(value) for value in scale)
    pose_text = " ".join(str(value) for value in pose)
    return f"""<?xml version='1.0'?>
<sdf version='1.6'>
  <model name='{escape(model_name)}'>
    <static>true</static>
    <link name='link'>
      <visual name='visual'>
        <pose>{pose_text}</pose>
        <geometry><mesh><uri>{escape(uri)}</uri><scale>{scale_text}</scale></mesh></geometry>
      </visual>
    </link>
  </model>
</sdf>
"""
