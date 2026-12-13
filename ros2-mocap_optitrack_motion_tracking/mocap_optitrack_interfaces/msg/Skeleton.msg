# Skeleton message for OptiTrack motion capture data
# This message represents a single skeleton with multiple bones (rigid bodies)

std_msgs/Header header

# Skeleton identification
int32 skeleton_id

# Skeleton name
string skeleton_name

# Array of rigid bodies that make up this skeleton (bones)
RigidBody[] bones

# Array of bone names (same order as bones array)
string[] bone_names

# Number of bones in this skeleton
int32 num_bones

# Skeleton validity flag
bool valid
