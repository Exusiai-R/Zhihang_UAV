uint8 STATE_READY=0
uint8 STATE_DEGRADED=1
uint8 STATE_LOST=2

std_msgs/Header header
string uav_id
uint8 state
bool runtime_ready
bool localization_ready
bool fusion_ready
float32 detector_output_age_sec
float32 localization_batch_age_sec
float32 pose_gap_ms
string reason
