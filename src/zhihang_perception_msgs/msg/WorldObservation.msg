std_msgs/Header header
string uav_id
uint8 class_id
string class_name
float32 confidence
geometry_msgs/Point position_enu
# Row-major 2x2 covariance: [xx, xy, yx, yy].
float32[4] covariance_xy
float32 localization_age_ms
