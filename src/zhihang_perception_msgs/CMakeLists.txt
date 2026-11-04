cmake_minimum_required(VERSION 3.0.2)
project(zhihang_perception_msgs)

find_package(catkin REQUIRED COMPONENTS
  geometry_msgs
  message_generation
  std_msgs
)

add_message_files(
  FILES
  Detection2D.msg
  Detection2DArray.msg
  PipelineHealth.msg
  TargetTrack.msg
  TargetTrackArray.msg
  WorldObservation.msg
  WorldObservationArray.msg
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
