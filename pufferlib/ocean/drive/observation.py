"""Shared Drive observation layout. Keep in sync with observation.h."""

MAX_GOAL_SPEED = 3.0  # m/s
REVERSE_ENABLED_IDX = 13
GOAL_SPEED_IDX = 17
GOAL_START = GOAL_SPEED_IDX + 1
LANE_START = GOAL_START + 6
HISTORY_START = LANE_START + 3
HISTORY_CAPACITY = 60
CLASSIC_EGO_FEATURES = HISTORY_START + 75


PARTNER_TOKENS = 63
ROAD_TOKENS = 200
TOKEN_FEATURES = 7

# Observation references (see observation.h).
OBS_REF_POSE = 0
OBS_REF_CELL = 4
OBS_REF_INFO = 5
OBS_REF_HEADER_WORDS = 6
OBS_REF_BITMASK_WORDS = 32
OBS_REF_WORDS = OBS_REF_HEADER_WORDS + OBS_REF_BITMASK_WORDS
OBS_REF_BITS = OBS_REF_BITMASK_WORDS * 32
OBS_REF_OVERFLOW = 0x10000
OBS_REF_VALID = 0x20000


def ego_features(dynamics_model="classic"):
    if dynamics_model == "classic":
        return CLASSIC_EGO_FEATURES
    if dynamics_model == "jerk":
        return CLASSIC_EGO_FEATURES + 3
    raise ValueError(f"Unknown dynamics model: {dynamics_model!r}")
