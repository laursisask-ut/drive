#ifndef DRIVE_OBSERVATION_H
#define DRIVE_OBSERVATION_H

// Keep in sync with observation.py.
#define MAX_GOAL_SPEED 3.0f
#define EGO_REVERSE_ENABLED_IDX 13
#define EGO_GOAL_SPEED_IDX 17
#define EGO_GOAL_START (EGO_GOAL_SPEED_IDX + 1)
#define EGO_LANE_START (EGO_GOAL_START + 6)
#define EGO_HISTORY_START (EGO_LANE_START + 3)
#define EGO_HISTORY_CAPACITY 60
#define CLASSIC_EGO_FEATURES (EGO_HISTORY_START + 75)

static inline int drive_ego_features(int dynamics_model) {
    return CLASSIC_EGO_FEATURES + (dynamics_model == 1 ? 3 : 0);
}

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
