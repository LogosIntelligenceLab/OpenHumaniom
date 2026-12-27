# SONIC v1.1 SMPL reference; metres/radians, standard skeleton, not raw XR points.
std_msgs/Header header
string stream_id
uint64 sequence
# Resampled host monotonic time, on a 50 Hz grid.
uint64 sample_timestamp_ns
uint32 schema_version
string asset
string source_stream_id
uint64 source_sequence
uint64 source_sample_timestamp_ns
bool paused
# Official FK output [0..21,39,54], expressed in the corrected root frame.
float32[72] joint_pos_root
float32[4] root_quat_wxyz
# left roll, right roll, left pitch, right pitch, left yaw, right yaw.
float32[6] wrist_joint_pos
EndEffectorReference[] hands
