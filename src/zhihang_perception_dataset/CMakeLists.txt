cmake_minimum_required(VERSION 3.0.2)
project(zhihang_perception_dataset)

find_package(catkin REQUIRED COMPONENTS
  cv_bridge
  gazebo_msgs
  geometry_msgs
  mavros_msgs
  rospy
  sensor_msgs
  std_msgs
)

catkin_python_setup()

catkin_package(CATKIN_DEPENDS cv_bridge gazebo_msgs geometry_msgs mavros_msgs rospy sensor_msgs std_msgs)

catkin_install_python(PROGRAMS
  scripts/spawn_team_camera.py
  scripts/build_model_bounds.py
  scripts/collect_controlled.py
  scripts/collect_flight.py
  scripts/move_specialized_targets.py
  scripts/estimate_capacity.py
  scripts/benchmark_onnx.py
  scripts/build_realview_v2_handoff.py
  scripts/build_audit_subset.py
  scripts/evaluate_manual_audit.py
  scripts/package_training_handoff.py
  scripts/finalize_dataset.py
  scripts/validate_dataset.py
  scripts/verify_projection_calibration.py
  scripts/migrate_dataset_workspace.py
  scripts/validate_dataset_workspace.py
  scripts/dataset_review_server.py
  scripts/prepare_suv_review_queue.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY config docs launch models web
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

install(PROGRAMS
  scripts/run_four_flight_passes.sh
  scripts/run_specialized_target_collection.sh
  scripts/run_specialized_target_campaign.sh
  scripts/complete_dataset_pipeline.sh
  scripts/start_dataset_review.sh
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

if(CATKIN_ENABLE_TESTING)
  catkin_add_nosetests(test)
endif()
