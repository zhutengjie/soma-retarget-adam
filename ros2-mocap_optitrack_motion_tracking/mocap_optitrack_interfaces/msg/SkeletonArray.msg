# Array of Skeleton messages for OptiTrack motion capture data
# This message contains all skeletons detected in a single frame

std_msgs/Header header

# Array of skeletons
Skeleton[] skeletons

# Number of skeletons in this frame
int32 num_skeletons
