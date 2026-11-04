cmake_minimum_required(VERSION 3.0.2)
project(zhihang_fleet_msgs)

find_package(catkin REQUIRED COMPONENTS
  geometry_msgs
  message_generation
  std_msgs
)

add_message_files(
  FILES
  RoutePoint.msg
  CoverageSegment.msg
  FleetUavStatus.msg
  FleetProgress.msg
)

add_service_files(
  FILES
  StagePlan.srv
  CommitPlan.srv
  Release.srv
  Directive.srv
)

generate_messages(
  DEPENDENCIES
  geometry_msgs
  std_msgs
)

catkin_package(
  CATKIN_DEPENDS
  geometry_msgs
  message_runtime
  std_msgs
)
