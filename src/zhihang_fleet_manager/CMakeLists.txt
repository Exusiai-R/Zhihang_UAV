cmake_minimum_required(VERSION 3.0.2)
project(zhihang_fleet_manager)

find_package(catkin REQUIRED COMPONENTS
  mavros_msgs
  rospy
  std_msgs
  std_srvs
  zhihang_fleet_msgs
  zhihang_runtime_common
)

catkin_python_setup()

catkin_package(CATKIN_DEPENDS mavros_msgs rospy std_msgs std_srvs zhihang_fleet_msgs zhihang_runtime_common)

catkin_install_python(PROGRAMS
  scripts/fleet_control_node.py
  scripts/fleet_shadow_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY config launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

if(CATKIN_ENABLE_TESTING)
  find_package(rostest REQUIRED)
  catkin_add_nosetests(test)
  add_rostest(test/fleet_control_default.test)
  add_rostest(test/fleet_control_cancel_start.test)
  add_rostest(test/fleet_control_hung_rpc.test)
  add_rostest(test/fleet_control_prearm_hard_fault.test)
  add_rostest(test/fleet_control_release_cancel.test)
  add_rostest(test/fleet_control_transaction.test)
  add_rostest(test/fleet_shadow.test)
endif()
