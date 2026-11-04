cmake_minimum_required(VERSION 3.0.2)
project(zhihang_score_adapter)

find_package(catkin REQUIRED COMPONENTS
  custom_msgs
  rospy
  std_srvs
  zhihang_fleet_msgs
  zhihang_perception_msgs
)

catkin_python_setup()
catkin_package()

catkin_install_python(PROGRAMS scripts/score_adapter_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})

if(CATKIN_ENABLE_TESTING)
  catkin_add_nosetests(test)
  find_package(rostest REQUIRED)
  add_rostest(test/score_shadow.test)
endif()
