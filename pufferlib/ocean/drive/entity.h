#ifndef PUFFER_DRIVE_ENTITY_H
#define PUFFER_DRIVE_ENTITY_H

#include <stdlib.h>
#include "observation.h"

#define MAX_ACTION_DELAY_STEPS 3
#define ACTION_QUEUE_CAPACITY (MAX_ACTION_DELAY_STEPS + 1)
#define MAX_AGENTS 16384  // 5120 policy vehicles + 2048 parked + 8192 pedestrians + 1024 obstacles.
#define MAX_HIDDEN_VEHICLES 3

// Autoware Mini Lexus SSC defaults (config/vehicle.yaml).
#define SSC_GEAR_RATIO 16.135f
#define AGR_COEF_A 15.713f
#define AGR_COEF_B 0.053f
#define AGR_COEF_C 0.042f

typedef struct {
    int entity_idx;
    int until_timestep; // Exclusive; zero marks an unused slot.
} HiddenVehicle;

typedef struct Entity Entity;
struct Entity {
    int type;
    int array_size;
    float* traj_x;
    float* traj_y;
    float* traj_z;
    float* traj_vx;
    float* traj_vy;
    float* traj_vz;
    float* traj_heading;
    int* traj_valid;
    float width;
    float length;
    float height;
    float goal_position_x;
    float goal_position_y;
    float goal_position_z;
    float init_goal_x;
    float init_goal_y;
    int multi_goal_count;
    int multi_goal_idx;
    float* multi_goal_position_x;
    float* multi_goal_position_y;
    float* multi_goal_position_z;
    int mark_as_expert;
    int collision_state;
    int collided_with_agent_idx;
    float metrics_array[6]; // metrics_array: [collision, offroad, reached_goal, lane_aligned, avg_displacement_error, lane_lateral_offset]
    float prev_x;
    float prev_y;
    float x;
    float y;
    float z;
    float vx;
    float vy;
    float vz;
    float heading;
    float heading_x;
    float heading_y;
    float lane_heading_angle_diff;
    int goal_timestep;
    int current_lane_idx;
    int valid;
    int respawn_timestep;
    int respawn_count;
    int collided_before_goal;
    int sampled_new_goal;
    int reached_goal_this_episode;
    int reached_final_goal;
    int num_goals_reached;
    int active_agent;
    float cumulative_displacement;
    int displacement_sample_count;
    float goal_radius;
    float goal_speed; // Arrival speed limit in m/s for intermediate stops.
    float max_speed;
    float lane_center_reward_coefficient;
    float comfort_reward_coefficient;
    float lane_align_reward_coefficient;
    float collision_reward_coefficient;
    float safety_reward_coefficient;
    float offroad_reward_coefficient;
    float stop_line_reward_coefficient;
    float priority_violation_reward_coefficient;
    float speed_limit_coefficient;
    float lane_center_bias;
    float object_detection_distance; // Actor visibility radius in meters; zero defaults to 50 m.
    // Midpoint radii in meters. Zero keeps the entire grid neighborhood visible.
    float road_edge_detection_distance;
    float centerline_detection_distance;
    // Per-observation token dropout probabilities. Zero keeps all visible tokens.
    float dropout_lane;
    float dropout_boundary;
    int observation_errors_enabled;
    float hide_other_vehicles_fraction; // Zero disables intermittent actor hiding.
    float friction_coefficient;
    float steering_gain; // Multiplier for SSC_GEAR_RATIO.
    float agr_coef_a;
    float agr_coef_b;
    float agr_coef_c;
    float acceleration_gain;

    // Jerk dynamics
    float a_long;
    float a_lat;
    float jerk_long;
    float jerk_lat;
    float steering_angle;
    float wheelbase;
    float low_steering_rate;
    float high_steering_rate;
    float low_steering_rate_error;
    float high_steering_rate_error;

    // Private actuator state; delay is fixed for an episode. Discrete indices
    // and continuous commands both fit exactly in these two-component rows.
    int action_delay_steps;
    int action_queue_head;
    float action_queue[ACTION_QUEUE_CAPACITY][2];

    // Ring of pre-action states and normalized commands selected by the policy.
    int ego_history_head;
    float ego_history[EGO_HISTORY_CAPACITY][7];

    HiddenVehicle hidden_vehicles[MAX_HIDDEN_VEHICLES];
    int hidden_vehicles_update_step; // Last sampled timestep + 1; zero means never.

    unsigned char random_goal_stops_enabled;
    unsigned char intermediate_stop; // Current goal requires a stop, but the route continues.
    unsigned char reverse_enabled;
    unsigned char reverse_steps; // Stopped -5 commands, held at the threshold while reversing.
    float max_control_noise; // Per-vehicle relative limit, also the m/s² limit when coasting.
};

static inline void free_entity_channels(Entity* entity) {
    // free trajectory arrays
    free(entity->traj_x);
    free(entity->traj_y);
    free(entity->traj_z);
    free(entity->traj_vx);
    free(entity->traj_vy);
    free(entity->traj_vz);
    free(entity->traj_heading);
    free(entity->traj_valid);
    free(entity->multi_goal_position_x);
    free(entity->multi_goal_position_y);
    free(entity->multi_goal_position_z);
}

#endif
