cmake_minimum_required(VERSION 3.0.2)
project(zhihang_single_uav)

find_package(catkin REQUIRED COMPONENTS
  geometry_msgs
  cv_bridge
  mavros_msgs
  rosgraph
  rospy
  sensor_msgs
  std_msgs
  std_srvs
  zhihang_fleet_msgs
  zhihang_perception_msgs
  zhihang_runtime_common
)

catkin_python_setup()

catkin_package(
  CATKIN_DEPENDS cv_bridge geometry_msgs mavros_msgs rosgraph rospy sensor_msgs std_msgs std_srvs zhihang_fleet_msgs zhihang_perception_msgs zhihang_runtime_common
)

catkin_install_python(PROGRAMS
  scripts/analyze_flight_qualification.py
  scripts/continuous_ground_proof_node.py
  scripts/dataset_frame_recorder_node.py
  scripts/interface_probe_node.py
  scripts/inference_frame_recorder_node.py
  scripts/pipeline_health_node.py
  scripts/safety_watchdog_node.py
  scripts/single_uav_mission_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY config docs launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

if(CATKIN_ENABLE_TESTING)
  find_package(rostest REQUIRED)
  catkin_add_nosetests(test)
  add_rostest(test/shadow_default.test)
  add_rostest(test/pipeline_health.test)
  add_rostest(test/single_uav_e2e.test)
  add_rostest(test/watchdog_failover.test)
endif()
