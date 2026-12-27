# SDK-decoded Axis Studio BVH, before FK/alignment/retargeting.
# Local translation in metres; local quaternion xyzw, SDK joint axes unchanged.
# parent_indices refers to joint_names; root has parent -1. No synthetic joints.
std_msgs/Header header
string stream_id
uint64 sequence
uint64 sample_timestamp_ns
string actor_name
uint32 actor_index
string[] joint_names
int32[] parent_indices
float64[] local_poses
# Optional SDK default offsets, metres. Empty when the BVH SDK reports NotSupported.
float64[] rest_positions
