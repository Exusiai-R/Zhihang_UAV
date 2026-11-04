cmake_minimum_required(VERSION 3.0.2)
project(zhihang_perception_runtime)

find_package(catkin REQUIRED COMPONENTS
  cv_bridge
  rospy
  sensor_msgs
  std_msgs
  zhihang_perception_msgs
  zhihang_runtime_common
)

catkin_python_setup()

catkin_package(CATKIN_DEPENDS cv_bridge rospy sensor_msgs std_msgs zhihang_perception_msgs zhihang_runtime_common)

catkin_install_python(PROGRAMS
  scripts/benchmark_shadow.py
  scripts/check_remote_inference.py
  scripts/central_perception_runtime_node.py
  scripts/perception_runtime_node.py
  scripts/remote_perception_runtime_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY config launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

if(CATKIN_ENABLE_TESTING)
  find_package(rostest REQUIRED)
  catkin_add_nosetests(test)
  add_rostest(test/runtime_ros.test)
endif()
