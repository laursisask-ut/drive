"""Shared Drive observation layout. Keep in sync with observation.h."""

MAX_GOAL_SPEED = 3.0  # m/s
REVERSE_ENABLED_IDX = 13
GOAL_SPEED_IDX = 17
GOAL_START = GOAL_SPEED_IDX + 1
LANE_START = GOAL_START + 6
HISTORY_START = LANE_START + 3
HISTORY_CAPACITY = 60
CLASSIC_EGO_FEATURES = HISTORY_START + 75


def ego_features(dynamics_model="classic"):
    if dynamics_model == "classic":
        return CLASSIC_EGO_FEATURES
    if dynamics_model == "jerk":
        return CLASSIC_EGO_FEATURES + 3
    raise ValueError(f"Unknown dynamics model: {dynamics_model!r}")
