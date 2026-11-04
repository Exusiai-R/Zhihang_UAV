uint8 STATE_TENTATIVE=0
uint8 STATE_CONFIRMED=1
uint8 STATE_COASTING=2

uint32 track_id
uint8 class_id
string class_name
float32 confidence
geometry_msgs/Point position_enu
# Dynamic-track endpoints observed by the detector.  Static tracks set both
# fields to their fused position so downstream adapters have one contract.
geometry_msgs/Point first_position_enu
geometry_msgs/Point last_observed_position_enu
geometry_msgs/Vector3 velocity_enu
# Row-major 2x2 position covariance: [xx, xy, yx, yy].
float32[4] covariance_xy
uint64 first_seen_ns
uint64 last_seen_ns
uint32 hit_count
uint32 miss_count
uint8 state
