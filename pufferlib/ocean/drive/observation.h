#ifndef DRIVE_OBSERVATION_H
#define DRIVE_OBSERVATION_H

// Drive policy interface. Keep in sync with observation.py.
static const float JERK_LONG[] = {-15.0f, -4.0f, 0.0f, 4.0f}; // m/s³
static const float JERK_LAT[] = {-4.0f, 0.0f, 4.0f};
enum {
    JERK_LONG_BINS = sizeof(JERK_LONG) / sizeof(JERK_LONG[0]),
    JERK_LAT_BINS = sizeof(JERK_LAT) / sizeof(JERK_LAT[0]),
};
#define MIN_DESIRED_A_LONG (-5.0f)
#define MAX_DESIRED_A_LONG 4.0f
#define MAX_DESIRED_A_LAT 4.0f
#define MAX_STEERING_ANGLE 0.667f

#define MAX_VEH_LEN 30.0f
#define MAX_GOAL_SPEED 3.0f
#define EGO_DESIRED_A_LONG_IDX 12
#define EGO_DESIRED_A_LAT_IDX 13
#define EGO_MAX_SPEED_IDX 14
#define EGO_REVERSE_ENABLED_IDX 15
#define EGO_WIDTH_IDX 16
#define EGO_LENGTH_IDX 17
#define EGO_WHEELBASE_IDX 18
#define EGO_GOAL_RADIUS_IDX 19
#define EGO_GOAL_SPEED_IDX 20
#define EGO_GOAL_START (EGO_GOAL_SPEED_IDX + 1)
#define EGO_LANE_START (EGO_GOAL_START + 6)
#define EGO_HISTORY_START (EGO_LANE_START + 3)
#define EGO_HISTORY_CAPACITY 60
#define EGO_FEATURES (EGO_HISTORY_START + 75)

// Optional compact description of each observation row ("observation references"), written next to the
// dense row when a buffer is attached. Road tokens are a subsequence of the agent's grid-cell road list;
// a bitmask over list positions plus the ego pose reproduces them exactly from the shared road table.
// Words: x, y, heading_x, heading_y (float bits), grid cell (-1: none), packed counts/flags, bitmask.
#define OBS_REF_POSE 0
#define OBS_REF_CELL 4
#define OBS_REF_INFO 5
#define OBS_REF_HEADER_WORDS 6
#define OBS_REF_BITMASK_WORDS 32
#define OBS_REF_WORDS (OBS_REF_HEADER_WORDS + OBS_REF_BITMASK_WORDS)
#define OBS_REF_BITS (OBS_REF_BITMASK_WORDS * 32)
// INFO = partners | roads << 8 | flags; VALID marks a written row, OVERFLOW a road list position past OBS_REF_BITS.
#define OBS_REF_OVERFLOW 0x10000
#define OBS_REF_VALID 0x20000

#endif
