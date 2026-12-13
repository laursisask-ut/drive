#ifndef DRIVE_OBSERVATION_H
#define DRIVE_OBSERVATION_H

// Keep in sync with observation.py.
#define MAX_GOAL_SPEED 3.0f
#define EGO_HISTORY_START 26
#define EGO_HISTORY_CAPACITY 60
#define CLASSIC_EGO_FEATURES (EGO_HISTORY_START + 75)

static inline int drive_ego_features(int dynamics_model) {
    return CLASSIC_EGO_FEATURES + (dynamics_model == 1 ? 3 : 0);
}

#endif
