cmake_minimum_required(VERSION 3.0.2)
project(zhihang_target_fusion)

find_package(catkin REQUIRED COMPONENTS
  geometry_msgs
  mavros_msgs
  rospy
  sensor_msgs
  std_msgs
  zhihang_perception_msgs
  zhihang_runtime_common
)

catkin_python_setup()

catkin_package(
  CATKIN_DEPENDS geometry_msgs mavros_msgs rospy sensor_msgs std_msgs zhihang_perception_msgs zhihang_runtime_common
)

catkin_install_python(PROGRAMS
  scripts/target_fusion_node.py
  scripts/target_localizer_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY config launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

if(CATKIN_ENABLE_TESTING)
  find_package(rostest REQUIRED)
  catkin_add_nosetests(test)
  add_rostest(test/localizer_ros.test)
  add_rostest(test/fusion_ros.test)
  add_rostest(test/fusion_three_ros.test)
endif()
