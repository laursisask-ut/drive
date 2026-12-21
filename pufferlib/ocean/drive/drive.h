#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <stddef.h>
#include <float.h>
#include <unistd.h>
#include <limits.h>
#include <math.h>
#include <assert.h>
#include <string.h>
#if defined(__SSE2__)
#include <immintrin.h>
#endif
#include "raylib.h"
#include "raymath.h"
#include "rlgl.h"
#include <time.h>
#include "error.h"
#include <lz4.h>
#include "entity.h"
#include "tartu_traffic_lights.h"
#include "tartu_virtual_stop_lines.h"

// Entity Types
#define NONE 0
#define VEHICLE 1
#define PEDESTRIAN 2
#define CYCLIST 3
#define ROAD_LANE 4
#define ROAD_LINE 5
#define ROAD_EDGE 6
#define STOP_SIGN 7
#define CROSSWALK 8
#define TRAFFIC_LIGHT_STOP_LINE 9
#define RIGHT_HAND_STOP_LINE 11
#define EVAL_TRAFFIC_LIGHT_LINE 98
#define EXIT_ORDER 99
#define MAX_EXIT_ORDER_AGENTS 32
#define MAP_OBSERVATION_ERRORS_FLAG 0x800
#define MAP_ENTITY_TYPE_MASK 0xFF
#define MAP_TRAFFIC_LIGHT_YIELD_FLAG 0x200
#define MAP_TRAFFIC_LIGHT_SEQUENCE_FLAG 0x400
#define MAP_LANE_LEFT_TURN_FLAG 0x1000
#define MAP_RANDOM_GOAL_STOPS_FLAG 0x2000
#define MAP_REVERSE_ENABLED_FLAG 0x4000

#define TRAFFIC_LIGHT_OFF 0
#define TRAFFIC_LIGHT_RED 1
#define TRAFFIC_LIGHT_YELLOW 2
#define TRAFFIC_LIGHT_GREEN 3
#define TRAFFIC_LIGHT_UPDATE_INTERVAL 5

#define INVALID_POSITION -10000.0f

// Route goals
#define MIN_DISTANCE_TO_GOAL 2.0f
#define INTERMEDIATE_STOP_PROBABILITY 0.10
#define GOAL_REWARD 0.33f

// Actions
#define NOOP 0
#define REVERSE_ENGAGE_STEPS 3
#define MAX_REVERSE_SPEED (5.0f / 3.6f)
#define REVERSE_REWARD (-0.0005f)

// Dynamics Models
#define CLASSIC 0
#define JERK 1
#define DEFAULT_ACCELERATION_JERK 4.0f  // m/s³
#define DEFAULT_BRAKE_RELEASE_JERK 10.0f  // m/s³
#define HARD_BRAKE_JERK (-8.0f)  // m/s³ for the -5 action
#define DEFAULT_STEERING_JERK 3.0f  // rad/s²

// collision state
#define NO_COLLISION 0
#define VEHICLE_COLLISION 1
#define OFFROAD 2
#define RED_TRAFFIC_LIGHT_CROSSED 3

#define SAFETY_MIN_SPEED 2.0f
#define SAFETY_TIME_SECONDS 2.0f
#define SAFETY_CLEARANCE 0.2f
#define SAFETY_COLLISION_FRACTION 0.01f

// Metrics array indices
#define COLLISION_IDX 0
#define OFFROAD_IDX 1
#define REACHED_GOAL_IDX 2
#define LANE_ALIGNED_IDX 3
#define AVG_DISPLACEMENT_ERROR_IDX 4
#define LANE_LATERAL_OFFSET_IDX 5

// grid cell size
#define GRID_CELL_SIZE 5.0f
#define MAX_ENTITIES_PER_CELL 30    // Depends on resolution of data Formula: 3 * (2 + GRID_CELL_SIZE*sqrt(2)/resolution) => For each entity type in gridmap, diagonal poly-lines -> sqrt(2), include diagonal ends -> 2

// Max road segment observation entities
#define MAX_ROAD_SEGMENT_OBSERVATIONS 200
#define MAX_VISIBLE_AGENTS 64
#define HIDDEN_VEHICLE_STEPS 30  // Three seconds at the 10 Hz simulation rate.
#define HIDDEN_VEHICLE_REVEAL_DISTANCE 2.0f
#define HIDDEN_VEHICLE_MIN_SPEED 2.0f
#define HIDDEN_VEHICLE_FRONT_DISTANCE 12.0f
#define HIDDEN_VEHICLE_FRONT_COS 0.95
// Observation Space Constants
#define MAX_SPEED 27.7f
#define DEFAULT_SPEED_LIMIT (50.0f / 3.6f) // Lane speed limit in m/s.
#define MAX_VEH_LEN 30.0f
#define MAX_VEH_WIDTH 15.0f
#define MAX_VEH_HEIGHT 10.0f
#define MIN_REL_GOAL_COORD -1000.0f
#define MAX_REL_GOAL_COORD 1000.0f
#define MIN_REL_AGENT_POS -1000.0f
#define MAX_REL_AGENT_POS 1000.0f
#define MAX_ORIENTATION_RAD 2 * PI
#define MIN_RG_COORD -1000.0f
#define MAX_RG_COORD 1000.0f
#define MAX_ROAD_SCALE 100.0f
#define MAX_ROAD_SEGMENT_LENGTH 100.0f

#define MAX_EXPORT_STEPS 1000
#define MAX_REPLAY_OBSERVATION_AGENTS 64  // Trajectories include every policy slot.
#define REPLAY_ACTION_COMPONENT_COUNT 2
#define REPLAY_ACTION_ACCELERATION_IDX 0
#define REPLAY_ACTION_STEERING_IDX 1
#define REPLAY_REWARD_COMPONENT_COUNT 13

#define REWARD_COMPONENT_GOAL 0
#define REWARD_COMPONENT_LANE_CENTER 1
#define REWARD_COMPONENT_COMFORT 2
#define REWARD_COMPONENT_LANE_ALIGNMENT 3
#define REWARD_COMPONENT_COLLISION 4
#define REWARD_COMPONENT_SAFETY 5
#define REWARD_COMPONENT_OFFROAD 6
#define REWARD_COMPONENT_STOP_LINE 7
#define REWARD_COMPONENT_VELOCITY 8
#define REWARD_COMPONENT_ADE 9
#define REWARD_COMPONENT_SPEED_LIMIT 10
#define REWARD_COMPONENT_PRIORITY_VIOLATION 11
#define REWARD_COMPONENT_REVERSE 12

#define COLLISION_COUNT_BINS 101
#define COLLISION_COUNT_BUCKETS 5151
#define COEFFICIENT_COUNT_BINS 100
#define LANE_CENTER_BIAS_BINS 100
#define LATERAL_OFFSET_BINS 100
#define LANE_CENTER_OFFSET_BUCKETS (LANE_CENTER_BIAS_BINS * LATERAL_OFFSET_BINS)
#define SPEED_COUNT_BINS 100

// Jerk action space (for JERK dynamics model)
static const float JERK_LONG[4] = {-15.0f, -4.0f, 0.0f, 4.0f};
static const float JERK_LAT[3] = {-4.0f, 0.0f, 4.0f};

static const float offsets[4][2] = {
        {-1, 1},  // top-left
        {1, 1},   // top-right
        {1, -1},  // bottom-right
        {-1, -1}  // bottom-left
    };

static const int collision_offsets[25][2] = {
    {-2, -2}, {-1, -2}, {0, -2}, {1, -2}, {2, -2},  // Top row
    {-2, -1}, {-1, -1}, {0, -1}, {1, -1}, {2, -1},  // Second row
    {-2,  0}, {-1,  0}, {0,  0}, {1,  0}, {2,  0},  // Middle row (including center)
    {-2,  1}, {-1,  1}, {0,  1}, {1,  1}, {2,  1},  // Fourth row
    {-2,  2}, {-1,  2}, {0,  2}, {1,  2}, {2,  2}   // Bottom row
};

struct timespec ts;

typedef struct Drive Drive;
typedef struct Client Client;
typedef struct Log Log;
typedef struct Graph Graph;
typedef struct AdjListNode AdjListNode;
typedef struct ReplayExportLog ReplayExportLog;

struct Log {
    float episode_return;
    float goal_reward;
    float lane_center_reward;
    float comfort_reward;
    float lane_alignment_reward;
    float collision_reward;
    float safety_reward;
    float offroad_reward;
    float stop_line_reward;
    float priority_violation_reward;
    float priority_violation_count;
    float velocity_reward;
    float reverse_reward;
    float ade_reward;
    float speed_limit_reward;
    float episode_length;
    float score;
    float offroad_rate;
    float stop_line_rate;
    float collision_rate;
    float num_goals_reached;
    float completion_rate;
    float dnf_rate;
    float n;
    float lane_alignment_rate;
    float avg_displacement_error;
    float active_agent_count;
    float expert_static_car_count;
    float static_car_count;
    float avg_offroad_per_agent;
    float avg_stop_line_per_agent;
    float avg_collisions_per_agent;
    float lane_lateral_offset;
    float lane_heading_angle_diff;
    float close_to_lane;
    float avg_distance_driven_per_agent;
    float priority_violations;
    float traffic_light_violations;
};

typedef struct StaticRoadEntity StaticRoadEntity;
struct StaticRoadEntity {
    int type;
    int array_size;
    float* traj_x;
    float* traj_y;
    float* traj_z;
    int traffic_light_idx;
    int traffic_light_off_type; // STOP_SIGN for yield rules, NONE for priority.
    float speed_limit; // m/s; zero uses DEFAULT_SPEED_LIMIT.
    int stop_line_id; // Tartu OSM way ID for a signal, or zero when unavailable.
    int turns_left; // ROAD_LANE with the OSM lanelet tag turn_direction=left.
    int crosswalk_id; // OSM lanelet ID, shared by both crosswalk boundaries.
};

typedef struct {
    const TrafficLightPlan* plan;
    int num_phases, phase, transition_step;
    bool yellow, scripted, scripted_active;
    unsigned scripted_green; // Stop-line columns with recorded green or outgoing yellow.
} TrafficLightController;

typedef struct TrafficLightState TrafficLightState;

struct TrafficLightState {
    int traffic_light_color;
    int traffic_light_transition_in;
    int* sequence; // Optional map states, indexed by absolute scenario timestep.
    int sequence_length;
    TrafficLightController* controller;
    int column; // Stop-line column in the controller's phase table.
};

typedef struct EvalTrafficLightLine {
    float x[2], y[2];
    int traffic_light_idx; // Zero-based ordinal among the map's type-9 records.
} EvalTrafficLightLine;

typedef struct ExitOrder {
    int array_size;
    float* traj_x;
    float* traj_y;
    int exit_order[MAX_EXIT_ORDER_AGENTS];
    int expected_exit_order[MAX_EXIT_ORDER_AGENTS];
    int exit_count;
    int expected_exit_count;
} ExitOrder;

void free_entity(Entity* entity) {
    free_entity_channels(entity);
}

// Utility functions
float relative_distance(float a, float b){
    float distance = sqrtf(powf(a - b, 2));
    return distance;
}

float relative_distance_2d(float x1, float y1, float x2, float y2){
    float dx = x2 - x1;
    float dy = y2 - y1;
    float distance = sqrtf(dx*dx + dy*dy);
    return distance;
}

float clip(float value, float min, float max) {
    if (value < min) return min;
    if (value > max) return max;
    return value;
}

static inline int rand_int_inclusive(int min_value, int max_value) {
    return min_value + rand() % (max_value - min_value + 1);
}

static inline float uniform_noise(float radius) {
    return radius * (2.0f * ((float)rand() / RAND_MAX) - 1.0f);
}

static inline int grid_map_entity_type(int type) {
    return (type >= ROAD_LANE && type <= TRAFFIC_LIGHT_STOP_LINE) || type == RIGHT_HAND_STOP_LINE;
}

static inline int sample_traffic_light_transition(int color) {
    switch (color) {
        case TRAFFIC_LIGHT_RED:
            return rand_int_inclusive(30, 60);
        case TRAFFIC_LIGHT_YELLOW:
            return rand_int_inclusive(30, 40);
        case TRAFFIC_LIGHT_GREEN:
            return rand_int_inclusive(30, 100);
        default:
            return 0;
    }
}

static inline float traffic_light_observation_value(int color) {
    switch (color) {
        case TRAFFIC_LIGHT_RED:
            return -0.5f;
        case TRAFFIC_LIGHT_YELLOW:
            return 0.0f;
        case TRAFFIC_LIGHT_GREEN:
            return 0.5f;
        case TRAFFIC_LIGHT_OFF:
        default:
            return -1.0f;
    }
}

static inline Color traffic_light_render_color(int color) {
    switch (color) {
        case TRAFFIC_LIGHT_RED:
            return RED;
        case TRAFFIC_LIGHT_YELLOW:
            return ORANGE;
        case TRAFFIC_LIGHT_GREEN:
            return GREEN;
        case TRAFFIC_LIGHT_OFF:
        default:
            return DARKGRAY;
    }
}

float compute_displacement_error(Entity* agent, int timestep) {
    // Check if timestep is within valid range
    if (timestep < 0 || timestep >= agent->array_size) {
        return 0.0f;
    }

    // Check if reference trajectory is valid at this timestep
    if (!agent->traj_valid[timestep]) {
        return 0.0f;
    }

    // Get reference position at current timestep, skip invalid ones
    float ref_x = agent->traj_x[timestep];
    float ref_y = agent->traj_y[timestep];

    if (ref_x == INVALID_POSITION || ref_y == INVALID_POSITION) {
        return 0.0f;
    }

    // Compute deltas: Euclidean distance between actual and reference position
    float dx = agent->x - ref_x;
    float dy = agent->y - ref_y;
    float displacement = sqrtf(dx*dx + dy*dy);

    return displacement;
}

typedef struct GridMapEntity GridMapEntity;
struct GridMapEntity {
    int entity_idx;  // Index into static_road_entities, independent of actor count.
    int geometry_idx;
};

// Geometry in world coordinates, prepared once in the immutable road grid.
typedef struct {
    float mid_x, mid_y, length, attribute, dir_x, dir_y, type_feature;
    int road_idx;
} RoadObservationSegment;

// Positions and segment headings stay constant while the agent remains
// in the same grid cell. Signal colours are still looked up every step.
typedef struct {
    float start[2], end[2], heading;
    int type, road, segment;
} RoadMetricSegment;

typedef struct {
    int key, count, capacity;
    RoadMetricSegment* segments;
} RoadMetricNeighborhood;

typedef struct {
    int cell_key, count, capacity, has_signals;
    RoadObservationSegment* segments;
    RoadMetricNeighborhood metrics;
} RoadObservationNeighborhood;

typedef struct {
    float x, y, dx, dy, length_squared, length;
    int road, segment;
} LaneProjectionSegment;

typedef struct GridMap GridMap;
struct GridMap {
    float top_left_x;
    float top_left_y;
    float bottom_right_x;
    float bottom_right_y;
    int grid_cols;
    int grid_rows;
    int cell_size_x;
    int cell_size_y;
    int* cell_entities_count;  // number of entities in each cell of the GridMap
    GridMapEntity** cells;  // list of gridEntities in each cell of the GridMap

    // Extras/Optimizations
    int vision_range;
    int* observation_offsets;  // Cell i occupies [offsets[i], offsets[i + 1]).
    RoadObservationSegment* observation_segments;
    LaneProjectionSegment* projection_segments;
    int* lane_offsets;    // Lane-only prefix counts in the original grid order.
    int* visible_offsets; // Cached spiral order for centers on or adjacent to mapped geometry.
    int16_t* visible_segments;
};

// Reward-only geometry. Keep these out of the road grid, observations and replays.
typedef struct {
    float x[2], y[2];
    float xmin, xmax, ymin, ymax;
    int lights[MAX_VIRTUAL_STOP_LINE_LIGHTS], num_lights;
} VirtualStopLine;

// Immutable geometry and spatial indices shared by environments. Each environment
// (and the Python map owner, when present) holds one reference. Traffic-light
// colors and timers belong to Drive, never to this shared map.
typedef struct StaticRoadMap {
    int ref_count;
    int num_roads;
    int num_traffic_lights;
    StaticRoadEntity* entities;
    VirtualStopLine* virtual_stop_lines;
    int num_virtual_stop_lines;
    float max_virtual_width;
    GridMap* grid_map;
    int* neighbor_offsets;
    Graph* topology_graph;
    int topology_initialized;
} StaticRoadMap;

struct ReplayExportLog {
    int capacity;
    int num_agents; // Policy slots with observations/actions.
    int num_actors; // Policy slots first, then background actors (including experts).
    int* actor_indices;
    float* traj_x;
    float* traj_y;
    float* traj_z;
    float* traj_vx;
    float* traj_vy;
    float* traj_vz;
    float* heading;
    int* valid;
    int* traffic_light_states; // Light-major, indexed by absolute scenario timestep.
    float* observations;
    float* reward_components;
    int* action_indices;
};

struct Drive {
    Client* client;
    float* observations;
    float* actions;
    float* rewards;
    unsigned char* terminals;
    unsigned char* truncations;
    Log log;
    Log* logs;
    int* collision_counts;
    int* expert_collision_counts;
    int* offroad_counts;
    int* stop_line_counts;
    int* comfort_violation_counts;
    int* lane_center_offset_counts;
    int* acceleration_action_counts;
    int* steering_action_counts;
    int* speed_counts;
    int num_agents;
    int active_agent_count;
    int* active_agent_indices;
    int action_type;
    int human_agent_idx;
    Entity* entities;
    ExitOrder* exit_orders;
    struct PriorityTracker* priority_tracker;
    int num_exit_orders;
    EvalTrafficLightLine* eval_traffic_light_lines;
    int num_eval_traffic_light_lines;
    int eval_traffic_light_violation;
    StaticRoadEntity* static_road_entities;
    StaticRoadMap* static_road_map;
    TrafficLightState* traffic_light_states;
    TrafficLightController* light_controllers;
    int num_light_controllers;
    Graph* topology_graph;
    int num_controllable_agents;
    int num_objects;
    int num_roads;
    int num_traffic_lights;
    int static_car_count;
    int* static_car_indices;
    int expert_static_car_count;
    int* expert_static_car_indices;
    int timestep;
    int init_steps;
    int dynamics_model;
    GridMap* grid_map;
    int* neighbor_offsets;
    float reward_vehicle_collision;
    float reward_offroad_collision;
    float reward_ade;
    char* map_name;
    float dt;
    float goal_radius;
    int control_all_agents;
    int deterministic_agent_selection;
    int play_exactly_once;
    int policy_agents_per_env;
    int logs_capacity;
    int use_goal_generation;
    char* ini_file;
    int scenario_length;
    int control_non_vehicles;
    int dynamic_map_generation;
    int traffic_lights_enabled;
    int has_traffic_light_sequences;
    int export_replay_enabled;
    char* replay_dir;
    ReplayExportLog export_log;
    RoadObservationNeighborhood* observation_neighborhoods;
    // Optional, owned by the caller: one OBS_REF_WORDS record per observation row, and the
    // traffic-light colors those rows were written with (tl_color_count entries).
    int32_t* obs_refs;
    int obs_ref_rows;
    int8_t* tl_colors;
    int tl_color_count;
};

static int inside_exit_order(const ExitOrder* order, float x, float y) {
    int inside = 0;
    for (int i = 0, j = order->array_size - 1; i < order->array_size; j = i++) {
        float xi = order->traj_x[i], yi = order->traj_y[i];
        float xj = order->traj_x[j], yj = order->traj_y[j];
        // Points on the boundary are still inside.
        if ((x - xi) * (yj - yi) == (y - yi) * (xj - xi) &&
            x >= fminf(xi, xj) && x <= fmaxf(xi, xj) &&
            y >= fminf(yi, yj) && y <= fmaxf(yi, yj)) return 1;
        if ((yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi)
            inside = !inside;
    }
    return inside;
}

static int exited_polygon(const ExitOrder* order, float prev_x, float prev_y, float x, float y) {
    // An invalid/expired expert trajectory is not a polygon exit.
    if (!isfinite(prev_x) || !isfinite(prev_y) || !isfinite(x) || !isfinite(y) ||
        prev_x == INVALID_POSITION || prev_y == INVALID_POSITION ||
        x == INVALID_POSITION || y == INVALID_POSITION) return 0;
    return inside_exit_order(order, prev_x, prev_y) && !inside_exit_order(order, x, y);
}

static void append_exit(int* order, int* count, int agent_idx) {
    if (*count == MAX_EXIT_ORDER_AGENTS) return;
    for (int i = 0; i < *count; i++) {
        if (order[i] == agent_idx) return;
    }
    order[(*count)++] = agent_idx;
}

static void reset_exit_orders(Drive* env) {
    for (int i = 0; i < env->num_exit_orders; i++) {
        ExitOrder* order = &env->exit_orders[i];
        order->exit_count = order->expected_exit_count = 0;
        // add_log runs before movement at scenario_length. Match that window;
        // exits on the same step are ordered by entity index in both sequences.
        for (int t = env->init_steps + 1; t < env->scenario_length; t++) {
            for (int idx = 0; idx < env->num_objects; idx++) {
                const Entity* e = &env->entities[idx];
                if (e->type != VEHICLE || t <= 0 || t >= e->array_size ||
                    (e->traj_valid && (!e->traj_valid[t - 1] || !e->traj_valid[t]))) continue;
                if (exited_polygon(order, e->traj_x[t - 1], e->traj_y[t - 1], e->traj_x[t], e->traj_y[t]))
                    append_exit(order->expected_exit_order, &order->expected_exit_count, idx);
            }
        }
    }
}

static void update_exit_orders(Drive* env) {
    for (int i = 0; i < env->num_exit_orders; i++) {
        ExitOrder* order = &env->exit_orders[i];
        for (int idx = 0; idx < env->num_objects; idx++) {
            const Entity* e = &env->entities[idx];
            if (e->type != VEHICLE) continue;
            if (!e->active_agent && e->mark_as_expert) {
                int t = env->timestep;
                if (t <= 0 || t >= e->array_size ||
                    (e->traj_valid && (!e->traj_valid[t - 1] || !e->traj_valid[t]))) continue;
            }
            if (exited_polygon(order, e->prev_x, e->prev_y, e->x, e->y))
                append_exit(order->exit_order, &order->exit_count, idx);
        }
    }
}

static int road_traffic_light_color(const Drive* env, const StaticRoadEntity* road) {
    int idx = road->traffic_light_idx;
    if (!env->traffic_lights_enabled || !env->traffic_light_states || idx < 0 || idx >= env->num_traffic_lights) {
        return TRAFFIC_LIGHT_OFF;
    }
    return env->traffic_light_states[idx].traffic_light_color;
}

static int effective_road_type(const Drive* env, const StaticRoadEntity* road) {
    if (road->type == TRAFFIC_LIGHT_STOP_LINE && road_traffic_light_color(env, road) == TRAFFIC_LIGHT_OFF)
        return road->traffic_light_off_type;
    return road->type;
}

static inline float road_speed_limit(const StaticRoadEntity* road) {
    return road->speed_limit > 0.0f ? road->speed_limit : DEFAULT_SPEED_LIMIT;
}

static inline float vehicle_max_speed(const Entity* agent) {
    return agent->max_speed > 0.0f ? fminf(agent->max_speed, MAX_SPEED) : MAX_SPEED;
}

static inline float compute_speed_limit_reward(const Drive* env, const Entity* agent, float speed) {
    if (agent->type != VEHICLE) return 0.0f;

    float speed_limit = DEFAULT_SPEED_LIMIT;
    if (agent->current_lane_idx >= 0 && agent->current_lane_idx < env->num_roads) {
        speed_limit = road_speed_limit(&env->static_road_entities[agent->current_lane_idx]);
    }
    float target_speed = fminf(speed_limit, vehicle_max_speed(agent));
    if (speed <= 0.9f * target_speed) return 0.0f;

    // Above 110%, penalize each additional 10% linearly up to twice the coefficient.
    float penalty_start = 1.1f * target_speed;
    if (speed >= penalty_start) {
        float penalty = (speed - penalty_start) / (0.1f * target_speed);
        return -agent->speed_limit_coefficient * fminf(penalty, 2.0f);
    }

    float phase = (penalty_start - speed) / target_speed * (5.0f * PI);
    return agent->speed_limit_coefficient * sinf(phase);
}

typedef struct {
    int candidates[MAX_AGENTS];
    int candidates_count;
    int forced_experts[MAX_AGENTS];
    int forced_experts_count;
    int statics[MAX_AGENTS];
    int statics_count;
} SelectionBuckets;

static inline void push_capped(int* arr, int* count, int val, int cap) {
    if (*count < cap) {
        arr[(*count)++] = val;
    }
}

static inline float ego_goal_distance_t0(const Entity* e) {
    // Requires traj_* arrays and goal position
    float cos_heading = cosf(e->traj_heading[0]);
    float sin_heading = sinf(e->traj_heading[0]);
    float goal_x = e->goal_position_x - e->traj_x[0];
    float goal_y = e->goal_position_y - e->traj_y[0];
    float rel_goal_x = goal_x * cos_heading + goal_y * sin_heading;
    float rel_goal_y = -goal_x * sin_heading + goal_y * cos_heading;
    return relative_distance_2d(0, 0, rel_goal_x, rel_goal_y);
}

static inline int vehicle_eligible_t0(const Entity* e) {
    if (e->traj_valid == NULL || e->traj_valid[0] != 1) return 0;
    float dist = ego_goal_distance_t0(e);
    return dist >= 2.0f;
}

static inline void fisher_yates_shuffle(int* arr, int n) {
    for (int i = n - 1; i > 0; --i) {
        int j = rand() % (i + 1);
        int tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
    }
}

static void scan_vehicles_initial(const Drive* env, SelectionBuckets* out, int control_all_agents) {
    out->candidates_count = 0;
    out->forced_experts_count = 0;
    out->statics_count = 0;

    for (int i = 0; i < env->num_objects; i++) {
        const Entity* e = &env->entities[i];
        if (e->type != VEHICLE) continue;

        int eligible = vehicle_eligible_t0(e);
        if (!eligible) {
            push_capped(out->statics, &out->statics_count, i, MAX_AGENTS);
            continue;
        }

        if (control_all_agents) {
            push_capped(out->candidates, &out->candidates_count, i, MAX_AGENTS);
        } else {
            if (e->mark_as_expert == 1) {
                push_capped(out->forced_experts, &out->forced_experts_count, i, MAX_AGENTS);
            } else {
                push_capped(out->candidates, &out->candidates_count, i, MAX_AGENTS);
            }
        }
    }
}
void add_log(Drive* env) {
    env->log.traffic_light_violations += env->eval_traffic_light_violation;
    for (int i = 0; i < env->num_exit_orders; i++) {
        const ExitOrder* order = &env->exit_orders[i];
        if (order->exit_count != order->expected_exit_count ||
            memcmp(order->exit_order, order->expected_exit_order, order->exit_count * sizeof(int)) != 0) {
            env->log.priority_violations += 1.0f;
            break; // One binary violation per episode, regardless of agent/polygon count.
        }
    }
    for(int i = 0; i < env->active_agent_count; i++){
        Entity* e = &env->entities[env->active_agent_indices[i]];

        if (e->multi_goal_count) {
            env->log.completion_rate += ((float)e->multi_goal_idx) / e->multi_goal_count;
        } else if (e->reached_goal_this_episode) {
            env->log.completion_rate += 1.0f;
        }
        int offroad = env->logs[i].offroad_rate;
        env->log.offroad_rate += offroad;
        int stop_line = env->logs[i].stop_line_rate;
        env->log.stop_line_rate += stop_line;
        int collided = env->logs[i].collision_rate;
        env->log.collision_rate += collided;
        float avg_offroad_per_agent = env->logs[i].avg_offroad_per_agent;
        env->log.avg_offroad_per_agent += avg_offroad_per_agent;
        float avg_stop_line_per_agent = env->logs[i].avg_stop_line_per_agent;
        env->log.avg_stop_line_per_agent += avg_stop_line_per_agent;
        float avg_collisions_per_agent = env->logs[i].avg_collisions_per_agent;
        env->log.avg_collisions_per_agent += avg_collisions_per_agent;
        int num_goals_reached = env->logs[i].num_goals_reached;
        env->log.num_goals_reached += num_goals_reached;
        if(e->reached_goal_this_episode && !e->collided_before_goal){
            env->log.score += 1.0f;
        }
        if(!offroad && !collided && !e->reached_goal_this_episode){
            env->log.dnf_rate += 1.0f;
        }
        int lane_aligned = env->logs[i].lane_alignment_rate;
        env->log.lane_alignment_rate += lane_aligned;
        float displacement_error = env->logs[i].avg_displacement_error;
        env->log.avg_displacement_error += displacement_error;
        env->log.lane_heading_angle_diff += env->logs[i].lane_heading_angle_diff;
        env->log.lane_lateral_offset += env->logs[i].lane_lateral_offset;
        env->log.close_to_lane += env->logs[i].close_to_lane;
        env->log.avg_distance_driven_per_agent += env->logs[i].avg_distance_driven_per_agent;
        env->log.episode_length += env->logs[i].episode_length;
        env->log.episode_return += env->logs[i].episode_return;
        env->log.goal_reward += env->logs[i].goal_reward;
        env->log.lane_center_reward += env->logs[i].lane_center_reward;
        env->log.comfort_reward += env->logs[i].comfort_reward;
        env->log.lane_alignment_reward += env->logs[i].lane_alignment_reward;
        env->log.collision_reward += env->logs[i].collision_reward;
        env->log.safety_reward += env->logs[i].safety_reward;
        env->log.offroad_reward += env->logs[i].offroad_reward;
        env->log.stop_line_reward += env->logs[i].stop_line_reward;
        env->log.priority_violation_reward += env->logs[i].priority_violation_reward;
        env->log.priority_violation_count += env->logs[i].priority_violation_count;
        env->log.velocity_reward += env->logs[i].velocity_reward;
        env->log.reverse_reward += env->logs[i].reverse_reward;
        env->log.ade_reward += env->logs[i].ade_reward;
        env->log.speed_limit_reward += env->logs[i].speed_limit_reward;
        // Log composition counts per agent so vec_log averaging recovers the per-env value
        env->log.active_agent_count += env->active_agent_count;
        env->log.expert_static_car_count += env->expert_static_car_count;
        env->log.static_car_count += env->static_car_count;
        env->log.n += 1;
    }
}

static inline void accumulate_reward_component(Log* log, int component, float reward) {
    switch (component) {
    case REWARD_COMPONENT_GOAL:
        log->goal_reward += reward;
        break;
    case REWARD_COMPONENT_LANE_CENTER:
        log->lane_center_reward += reward;
        break;
    case REWARD_COMPONENT_COMFORT:
        log->comfort_reward += reward;
        break;
    case REWARD_COMPONENT_LANE_ALIGNMENT:
        log->lane_alignment_reward += reward;
        break;
    case REWARD_COMPONENT_COLLISION:
        log->collision_reward += reward;
        break;
    case REWARD_COMPONENT_SAFETY:
        log->safety_reward += reward;
        break;
    case REWARD_COMPONENT_OFFROAD:
        log->offroad_reward += reward;
        break;
    case REWARD_COMPONENT_STOP_LINE:
        log->stop_line_reward += reward;
        break;
    case REWARD_COMPONENT_PRIORITY_VIOLATION:
        log->priority_violation_reward += reward;
        break;
    case REWARD_COMPONENT_VELOCITY:
        log->velocity_reward += reward;
        break;
    case REWARD_COMPONENT_REVERSE:
        log->reverse_reward += reward;
        break;
    case REWARD_COMPONENT_ADE:
        log->ade_reward += reward;
        break;
    case REWARD_COMPONENT_SPEED_LIMIT:
        log->speed_limit_reward += reward;
        break;
    default:
        break;
    }
}

static inline void record_reward_component(Drive* env, int agent_slot, int component, float reward) {
    if (reward == 0.0f) {
        return;
    }

    env->logs[agent_slot].episode_return += reward;
    accumulate_reward_component(&env->logs[agent_slot], component, reward);

    if (env->export_replay_enabled &&
        env->export_log.reward_components != NULL &&
        agent_slot < env->export_log.num_agents &&
        env->timestep < env->export_log.capacity &&
        component < REPLAY_REWARD_COMPONENT_COUNT) {
        size_t export_idx =
            ((size_t)agent_slot * env->export_log.capacity + (size_t)env->timestep) * REPLAY_REWARD_COMPONENT_COUNT +
            (size_t)component;
        env->export_log.reward_components[export_idx] += reward;
    }
}


static inline int clipped_scaled_bin(float value, float scale, int bin_count) {
    if (!isfinite(value)) {
        return 0;
    }

    int bin = (int)(value * scale);
    if (bin < 0) {
        return 0;
    }
    if (bin >= bin_count) {
        return bin_count - 1;
    }
    return bin;
}

static inline int clipped_range_bin(float value, float min_value, float max_value, int bin_count) {
    if (!isfinite(value) || value <= min_value) {
        return 0;
    }
    if (value >= max_value) {
        return bin_count - 1;
    }

    float scale = (float)bin_count / (max_value - min_value);
    int bin = (int)((value - min_value) * scale);
    if (bin < 0) {
        return 0;
    }
    if (bin >= bin_count) {
        return bin_count - 1;
    }
    return bin;
}

static inline void record_lane_center_offset_count(Drive* env, float lateral_offset, float lane_center_bias) {
    int lateral_offset_bin = clipped_range_bin(lateral_offset, -2.0f, 2.0f, LATERAL_OFFSET_BINS);
    int lane_center_bias_bin = clipped_range_bin(lane_center_bias, -0.3f, 0.3f, LANE_CENTER_BIAS_BINS);
    int joint_bin_idx = lateral_offset_bin * LANE_CENTER_BIAS_BINS + lane_center_bias_bin;
    env->lane_center_offset_counts[joint_bin_idx]++;
}

static inline void record_speed_count(Drive* env, Entity* agent) {
    float speed = sqrtf(agent->vx*agent->vx + agent->vy*agent->vy);
    int speed_bin = clipped_scaled_bin(speed / vehicle_max_speed(agent), 100.0f, SPEED_COUNT_BINS);
    env->speed_counts[speed_bin]++;
}

static inline void record_discrete_classic_action(
    Drive* env, int agent_slot, int acceleration_index, int steering_index) {
    if (acceleration_index >= 0 && acceleration_index < CLASSIC_ACCELERATION_ACTION_BINS) {
        env->acceleration_action_counts[acceleration_index]++;
    }
    if (steering_index >= 0 && steering_index < CLASSIC_STEERING_ACTION_BINS) {
        env->steering_action_counts[steering_index]++;
    }

    if (!env->export_replay_enabled ||
        env->export_log.action_indices == NULL ||
        agent_slot >= env->export_log.num_agents ||
        env->timestep >= env->export_log.capacity) {
        return;
    }

    size_t export_idx =
        ((size_t)agent_slot * env->export_log.capacity + (size_t)env->timestep) * REPLAY_ACTION_COMPONENT_COUNT;
    env->export_log.action_indices[export_idx + REPLAY_ACTION_ACCELERATION_IDX] = acceleration_index;
    env->export_log.action_indices[export_idx + REPLAY_ACTION_STEERING_IDX] = steering_index;
}


static void record_replay_trajectories(Drive* env) {
    if (!env->export_replay_enabled || !env->export_log.traj_x ||
        env->timestep < 0 || env->timestep >= env->export_log.capacity) return;

    // The first num_agents slots still match agent_XX.bin / observation rows.
    for (int slot = 0; slot < env->export_log.num_actors; slot++) {
        const Entity* e = &env->entities[env->export_log.actor_indices[slot]];
        size_t index = (size_t)slot * env->export_log.capacity + env->timestep;
        env->export_log.traj_x[index] = e->x;
        env->export_log.traj_y[index] = e->y;
        env->export_log.traj_z[index] = e->z;
        env->export_log.traj_vx[index] = e->vx;
        env->export_log.traj_vy[index] = e->vy;
        env->export_log.traj_vz[index] = e->vz;
        env->export_log.heading[index] = e->heading;
        int valid = isfinite(e->x) && isfinite(e->y) &&
            e->x != INVALID_POSITION && e->y != INVALID_POSITION;
        if (!e->active_agent && e->mark_as_expert && !env->dynamic_map_generation)
            valid = valid && env->timestep < e->array_size && e->traj_valid[env->timestep];
        env->export_log.valid[index] = valid;
    }
    for (int i = 0; i < env->num_traffic_lights; i++)
        env->export_log.traffic_light_states[(size_t)i * env->export_log.capacity + env->timestep] =
            env->traffic_lights_enabled ? env->traffic_light_states[i].traffic_light_color : TRAFFIC_LIGHT_OFF;
}


struct AdjListNode {
    int dest;
    struct AdjListNode* next;
};

struct Graph {
    int V;
    struct AdjListNode** array;
};

// Function to create a new adjacency list node
struct AdjListNode* newAdjListNode(int dest) {
    struct AdjListNode* newNode = malloc(sizeof(struct AdjListNode));
    newNode->dest = dest;
    newNode->next = NULL;
    return newNode;
}

// Function to create a graph of V vertices
struct Graph* createGraph(int V) {
    struct Graph* graph = malloc(sizeof(struct Graph));
    graph->V = V;
    graph->array = calloc(V, sizeof(struct AdjListNode*));
    return graph;
}

// Function to get next lanes from a given lane entity index
// Returns the number of next lanes found, fills next_lanes array with entity indices
int getNextLanes(struct Graph* graph, int entity_idx, int* next_lanes, int max_lanes) {
    if (!graph || entity_idx < 0 || entity_idx >= graph->V) {
        return 0;
    }

    int count = 0;
    struct AdjListNode* node = graph->array[entity_idx];

    while (node && count < max_lanes) {
        next_lanes[count] = node->dest;
        count++;
        node = node->next;
    }

    return count;
}

// Function to free the topology graph
void freeTopologyGraph(struct Graph* graph) {
    if (!graph) return;

    for (int i = 0; i < graph->V; i++) {
        struct AdjListNode* node = graph->array[i];
        while (node) {
            struct AdjListNode* temp = node;
            node = node->next;
            free(temp);
        }
    }

    free(graph->array);
    free(graph);
}

static void free_static_road_entities(StaticRoadEntity* roads, int count) {
    if (!roads) return;
    for (int i = 0; i < count; i++) {
        free(roads[i].traj_x);
        free(roads[i].traj_y);
        free(roads[i].traj_z);
    }
    free(roads);
}

static void free_grid_map(GridMap* grid) {
    if (!grid) return;
    for (int i = 0; i < grid->grid_cols * grid->grid_rows; i++) free(grid->cells[i]);
    free(grid->cells);
    free(grid->cell_entities_count);
    free(grid->observation_offsets);
    free(grid->observation_segments);
    free(grid->lane_offsets);
    free(grid->projection_segments);
    free(grid->visible_offsets);
    free(grid->visible_segments);
    free(grid);
}

static void release_static_road_map(StaticRoadMap* map) {
    if (!map || --map->ref_count > 0) return;
    free_static_road_entities(map->entities, map->num_roads);
    free(map->virtual_stop_lines);
    free_grid_map(map->grid_map);
    free(map->neighbor_offsets);
    freeTopologyGraph(map->topology_graph);
    free(map);
}

static void acquire_static_road_map(Drive* env, StaticRoadMap* map) {
    map->ref_count++;
    env->static_road_map = map;
    env->static_road_entities = map->entities;
    env->num_roads = map->num_roads;
    env->num_traffic_lights = map->num_traffic_lights;
    env->grid_map = map->grid_map;
    env->neighbor_offsets = map->neighbor_offsets;
    env->topology_graph = map->topology_graph;
}

// Compatibility for generators returning the old combined Entity allocation.
// Transfer trajectory ownership, then release the combined array itself.
static void split_legacy_entities(Drive* env) {
    Entity* combined = env->entities;
    env->entities = (Entity*)calloc(env->num_objects, sizeof(Entity));
    memcpy(env->entities, combined, env->num_objects * sizeof(Entity));
    env->static_road_entities = (StaticRoadEntity*)calloc(env->num_roads, sizeof(StaticRoadEntity));
    int traffic_light_idx = 0;
    for (int i = 0; i < env->num_roads; i++) {
        Entity* e = &combined[env->num_objects + i];
        StaticRoadEntity* road = &env->static_road_entities[i];
        road->type = e->type & MAP_ENTITY_TYPE_MASK;
        road->turns_left = road->type == ROAD_LANE && (e->type & MAP_LANE_LEFT_TURN_FLAG);
        road->traffic_light_off_type = (e->type & MAP_TRAFFIC_LIGHT_YIELD_FLAG) ? STOP_SIGN : NONE;
        road->array_size = e->array_size;
        road->traj_x = e->traj_x;
        road->traj_y = e->traj_y;
        road->traj_z = e->traj_z;
        road->traffic_light_idx = road->type == TRAFFIC_LIGHT_STOP_LINE ? traffic_light_idx++ : -1;
        road->speed_limit = DEFAULT_SPEED_LIMIT;
        e->traj_x = e->traj_y = e->traj_z = NULL;
        free_entity(e);
    }
    free(combined);
}


Entity* load_map_binary(const char* filename, Drive* env) {
    FILE* file = fopen(filename, "rb");
    if (!file) return NULL;
    fread(&env->num_objects, sizeof(int), 1, file);
    fread(&env->num_roads, sizeof(int), 1, file);
    Entity* entities = (Entity*)calloc(env->num_objects, sizeof(Entity));
    env->static_road_entities = (StaticRoadEntity*)calloc(env->num_roads, sizeof(StaticRoadEntity));
    int num_records = env->num_objects + env->num_roads;
    env->num_roads = 0;
    int traffic_light_idx = 0;
    int initial_scenario_length = env->scenario_length;
    for (int i = 0; i < num_records; i++) {
        Entity road_record = {0};
        Entity* e = i < env->num_objects ? &entities[i] : &road_record;
	    // Read base entity data
        fread(&e->type, sizeof(int), 1, file);
        e->observation_errors_enabled = (e->type & MAP_OBSERVATION_ERRORS_FLAG) != 0;
        e->random_goal_stops_enabled = (e->type & MAP_RANDOM_GOAL_STOPS_FLAG) != 0;
        e->reverse_enabled = (e->type & MAP_REVERSE_ENABLED_FLAG) != 0;
        int is_v2 = (e->type & 256) != 0;
        int has_light_sequence = (e->type & MAP_TRAFFIC_LIGHT_SEQUENCE_FLAG) != 0;
        int turns_left = (e->type & MAP_LANE_LEFT_TURN_FLAG) != 0;
        int light_off_type = (e->type & MAP_TRAFFIC_LIGHT_YIELD_FLAG) ? STOP_SIGN : NONE;
        e->type &= MAP_ENTITY_TYPE_MASK;
        fread(&e->array_size, sizeof(int), 1, file);
        // Allocate arrays based on type
        int size = e->array_size;
        e->traj_x = (float*)malloc(size * sizeof(float));
        e->traj_y = (float*)malloc(size * sizeof(float));
        e->traj_z = (float*)malloc(size * sizeof(float));
        if (e->type == VEHICLE || e->type == PEDESTRIAN || e->type == CYCLIST) {  // Object type
            if (initial_scenario_length == 0 && size > env->scenario_length) env->scenario_length = size;
            // Allocate arrays for object-specific data
            e->traj_vx = (float*)malloc(size * sizeof(float));
            e->traj_vy = (float*)malloc(size * sizeof(float));
            e->traj_vz = (float*)malloc(size * sizeof(float));
            e->traj_heading = (float*)malloc(size * sizeof(float));
            e->traj_valid = (int*)malloc(size * sizeof(int));
        } else {
            // Roads don't use these arrays
            e->traj_vx = NULL;
            e->traj_vy = NULL;
            e->traj_vz = NULL;
            e->traj_heading = NULL;
            e->traj_valid = NULL;
        }
        // Read array data
        fread(e->traj_x, sizeof(float), size, file);
        fread(e->traj_y, sizeof(float), size, file);
        fread(e->traj_z, sizeof(float), size, file);
        if (e->type == VEHICLE || e->type == PEDESTRIAN || e->type == CYCLIST) {  // Object type
            fread(e->traj_vx, sizeof(float), size, file);
            fread(e->traj_vy, sizeof(float), size, file);
            fread(e->traj_vz, sizeof(float), size, file);
            fread(e->traj_heading, sizeof(float), size, file);
            fread(e->traj_valid, sizeof(int), size, file);

            // Reasonable defaults, needed for validation runs
            e->max_speed = 55/3.6f;
            e->lane_center_reward_coefficient = 2.5e-3;
            e->comfort_reward_coefficient = 0.01f;
            e->lane_align_reward_coefficient = 2.5e-2f;
            e->collision_reward_coefficient = 1.0f;
            e->safety_reward_coefficient = 1.0f;
            e->offroad_reward_coefficient = 1.0f;
            e->stop_line_reward_coefficient = 1.0f;
            e->priority_violation_reward_coefficient = 1.0f;
            e->speed_limit_coefficient = 2e-3f;
            e->lane_center_bias = 0.0f;
            e->goal_radius = 1.0f;
            e->goal_speed = 1.0f; // Fixed for binary maps used by validation and visualize.
        }
        // Read remaining scalar fields
        fread(&e->width, sizeof(float), 1, file);
        fread(&e->length, sizeof(float), 1, file);
        fread(&e->height, sizeof(float), 1, file);
        fread(&e->goal_position_x, sizeof(float), 1, file);
        fread(&e->goal_position_y, sizeof(float), 1, file);
        fread(&e->goal_position_z, sizeof(float), 1, file);
        fread(&e->mark_as_expert, sizeof(int), 1, file);
        if (is_v2) {
            fread(&e->multi_goal_count, sizeof(int), 1, file);
            if (e->multi_goal_count > 0) {
                e->multi_goal_position_x = (float*)malloc(e->multi_goal_count * sizeof(float));
                e->multi_goal_position_y = (float*)malloc(e->multi_goal_count * sizeof(float));
                e->multi_goal_position_z = (float*)malloc(e->multi_goal_count * sizeof(float));
                fread(e->multi_goal_position_x, sizeof(float), e->multi_goal_count, file);
                fread(e->multi_goal_position_y, sizeof(float), e->multi_goal_count, file);
                fread(e->multi_goal_position_z, sizeof(float), e->multi_goal_count, file);
            }
        }
        if (i >= env->num_objects) {
            if (e->type == EVAL_TRAFFIC_LIGHT_LINE) {
                assert(e->array_size == 2);
                env->eval_traffic_light_lines = realloc(env->eval_traffic_light_lines,
                    (env->num_eval_traffic_light_lines + 1) * sizeof(EvalTrafficLightLine));
                EvalTrafficLightLine* line = &env->eval_traffic_light_lines[env->num_eval_traffic_light_lines++];
                memcpy(line->x, e->traj_x, sizeof(line->x));
                memcpy(line->y, e->traj_y, sizeof(line->y));
                line->traffic_light_idx = e->mark_as_expert;
                free_entity(e);
                continue;
            }
            // Type 99 uses the existing road record format, but owns only XY.
            if (e->type == EXIT_ORDER) {
                env->exit_orders = realloc(env->exit_orders, (env->num_exit_orders + 1) * sizeof(ExitOrder));
                env->exit_orders[env->num_exit_orders++] = (ExitOrder){
                    .array_size = e->array_size, .traj_x = e->traj_x, .traj_y = e->traj_y,
                };
                e->traj_x = e->traj_y = NULL;
                free_entity(e);
                continue;
            }
            StaticRoadEntity* road = &env->static_road_entities[env->num_roads++];
            road->type = e->type;
            road->turns_left = road->type == ROAD_LANE && turns_left;
            road->array_size = e->array_size;
            road->traj_x = e->traj_x;
            road->traj_y = e->traj_y;
            road->traj_z = e->traj_z;
            road->traffic_light_idx = road->type == TRAFFIC_LIGHT_STOP_LINE ? traffic_light_idx++ : -1;
            road->traffic_light_off_type = light_off_type;
            road->speed_limit = DEFAULT_SPEED_LIMIT;
            if (road->type == CROSSWALK && e->mark_as_expert > 1) road->crosswalk_id = e->mark_as_expert;
            if (road->type == TRAFFIC_LIGHT_STOP_LINE) {
                // Current writers use the road record's final integer for the OSM
                // way ID. Legacy writers left it zero or used a boolean expert flag.
                if (e->mark_as_expert > 1) road->stop_line_id = e->mark_as_expert;
                env->traffic_light_states = realloc(env->traffic_light_states,
                    traffic_light_idx * sizeof(TrafficLightState));
                TrafficLightState* state = &env->traffic_light_states[road->traffic_light_idx];
                *state = (TrafficLightState){0};
                if (has_light_sequence) {
                    fread(&state->sequence_length, sizeof(int), 1, file);
                    assert(state->sequence_length > 0);
                    state->sequence = malloc(state->sequence_length * sizeof(int));
                    fread(state->sequence, sizeof(int), state->sequence_length, file);
                    for (int t = 0; t < state->sequence_length; t++)
                        assert(state->sequence[t] >= TRAFFIC_LIGHT_OFF && state->sequence[t] <= TRAFFIC_LIGHT_GREEN);
                    env->has_traffic_light_sequences = 1;
                }
            }
            e->traj_x = e->traj_y = e->traj_z = NULL;
            free_entity(e);
        }
    }
    env->num_traffic_lights = traffic_light_idx;
    for (int i = 0; i < env->num_eval_traffic_light_lines; i++) {
        int idx = env->eval_traffic_light_lines[i].traffic_light_idx;
        assert(idx >= 0 && idx < env->num_traffic_lights);
    }
    fclose(file);
    return entities;
}

static void clear_action_queue(const Drive* env, Entity* agent) {
    agent->reverse_steps = 0;
    float longitudinal = 0.0f, lateral = 0.0f;
    if (env->action_type != 1) {
        longitudinal = env->dynamics_model == CLASSIC ? 3.0f : 2.0f;
        lateral = env->dynamics_model == CLASSIC ? 6.0f : 1.0f;
    }
    agent->action_queue_head = 0;
    for (int i = 0; i < ACTION_QUEUE_CAPACITY; i++) {
        agent->action_queue[i][0] = longitudinal;
        agent->action_queue[i][1] = lateral;
    }
}

static int sample_action_delay_steps(void) {
    // Rejection avoids modulo bias so all supported delays are equally likely.
    const unsigned int choices = MAX_ACTION_DELAY_STEPS + 1;
    const unsigned int limit = (unsigned int)RAND_MAX - ((unsigned int)RAND_MAX + 1u) % choices;
    unsigned int sample;
    do {
        sample = (unsigned int)rand();
    } while (sample > limit);
    return sample % choices;
}

static void reset_action_delay(const Drive* env, Entity* agent) {
    agent->acceleration_delay_steps = sample_action_delay_steps();
    agent->steering_delay_steps = sample_action_delay_steps();
    clear_action_queue(env, agent);
}

static void delay_agent_action(Entity* agent, float action[2]) {
    int head = agent->action_queue_head;
    agent->action_queue[head][0] = action[0];
    agent->action_queue[head][1] = action[1];
    int acceleration_idx = (head + ACTION_QUEUE_CAPACITY - agent->acceleration_delay_steps) % ACTION_QUEUE_CAPACITY;
    int steering_idx = (head + ACTION_QUEUE_CAPACITY - agent->steering_delay_steps) % ACTION_QUEUE_CAPACITY;
    action[0] = agent->action_queue[acceleration_idx][0];
    action[1] = agent->action_queue[steering_idx][1];
    agent->action_queue_head = (head + 1) % ACTION_QUEUE_CAPACITY;
}

static inline int drive_observation_size(const Drive* env) {
    return drive_ego_features(env->dynamics_model) + (MAX_VISIBLE_AGENTS - 1) * 7
        + MAX_ROAD_SEGMENT_OBSERVATIONS * 7;
}

static inline bool moving_backwards(const Entity* agent) {
    return agent->vx * agent->heading_x + agent->vy * agent->heading_y < 0.0f;
}

static inline float signed_speed(const Entity* agent) {
    float speed = hypotf(agent->vx, agent->vy);
    return moving_backwards(agent) ? -speed : speed;
}

static void record_ego_history(Entity* agent, float longitudinal, float lateral) {
    float* sample = agent->ego_history[agent->ego_history_head];
    sample[0] = agent->x;
    sample[1] = agent->y;
    sample[2] = agent->heading_x;
    sample[3] = agent->heading_y;
    sample[4] = signed_speed(agent);
    sample[5] = longitudinal;
    sample[6] = lateral;
    agent->ego_history_head = (agent->ego_history_head + 1) % EGO_HISTORY_CAPACITY;
}

static void reset_ego_history(Entity* agent) {
    agent->ego_history_head = 0;
    // Clamp unavailable history to the initial state, with neutral controls.
    record_ego_history(agent, 0.0f, 0.0f);
    for (int i = 1; i < EGO_HISTORY_CAPACITY; i++)
        memcpy(agent->ego_history[i], agent->ego_history[0], sizeof(agent->ego_history[0]));
    agent->ego_history_head = 0;
}

static void reset_hidden_vehicles(Entity* agent) {
    memset(agent->hidden_vehicles, 0, sizeof(agent->hidden_vehicles));
    agent->hidden_vehicles_update_step = 0;
}

static inline void reset_dynamics(Entity* agent) {
    agent->a_long = 0.0f;
    agent->a_lat = 0.0f;
    agent->jerk_long = 0.0f;
    agent->jerk_lat = 0.0f;
    agent->last_acceleration_command = 0.0f;
    agent->acceleration_peak = 0.0f;
    if (agent->acceleration_jerk <= 0.0f)
        agent->acceleration_jerk = DEFAULT_ACCELERATION_JERK;
    if (agent->brake_release_jerk <= 0.0f)
        agent->brake_release_jerk = DEFAULT_BRAKE_RELEASE_JERK;
    agent->steering_angle = 0.0f;
    agent->steering_rate = 0.0f;
    if (agent->steering_jerk <= 0.0f)
        agent->steering_jerk = DEFAULT_STEERING_JERK;
}

void set_start_position(Drive* env){
    //InitWindow(800, 600, "GPU Drive");
    //BeginDrawing();
    for(int i = 0; i < env->num_objects; i++){
        int is_active = 0;
        for(int j = 0; j < env->active_agent_count; j++){
            if(env->active_agent_indices[j] == i){
                is_active = 1;
                break;
            }
        }
        Entity* e = &env->entities[i];
        reset_hidden_vehicles(e);

        // Clamp init_steps to ensure we don't go out of bounds
        int step = env->init_steps;
        if (step >= e->array_size) step = e->array_size - 1;
        if (step < 0) step = 0;

        e->x = e->traj_x[step];
        e->y = e->traj_y[step];
        e->z = e->traj_z[step];
        e->prev_x = e->x;
        e->prev_y = e->y;

        if(e->type > CYCLIST || e->type == 0){
            continue;
        }
        if(is_active == 0){
            e->collided_before_goal = 0;
            if (e->mark_as_expert == 0) {
                e->vx = 0;
                e->vy = 0;
                e->vz = 0;
            } else {
                e->vx = e->traj_vx[step];
                e->vy = e->traj_vy[step];
                e->vz = e->traj_vz[step];
            }
        } else {
            e->vx = e->traj_vx[step];
            e->vy = e->traj_vy[step];
            e->vz = e->traj_vz[step];
        }
        e->heading = e->traj_heading[step];
        e->heading_x = cosf(e->heading);
        e->heading_y = sinf(e->heading);
        e->valid = e->traj_valid[step];
        e->collision_state = 0;
        e->metrics_array[COLLISION_IDX] = 0.0f; // vehicle collision
        e->metrics_array[OFFROAD_IDX] = 0.0f; // offroad
        e->metrics_array[REACHED_GOAL_IDX] = 0.0f; // reached goal
        e->metrics_array[LANE_ALIGNED_IDX] = 0.0f; // lane aligned
        e->metrics_array[AVG_DISPLACEMENT_ERROR_IDX] = 0.0f; // avg displacement error
        e->metrics_array[LANE_LATERAL_OFFSET_IDX] = -100.0f;
        e->current_lane_idx = -1;
        e->cumulative_displacement = 0.0f;
        e->displacement_sample_count = 0;
        e->respawn_timestep = -1;
        e->respawn_count = 0;

        // Dynamics
        reset_dynamics(e);
        if (e->wheelbase == 0.0f) e->wheelbase = 0.6f * e->length;
        if (is_active) {
            reset_action_delay(env, e);
            reset_ego_history(e);
        }
    }
    reset_exit_orders(env);
    env->eval_traffic_light_violation = 0;
    //EndDrawing();
}

int getGridIndex(Drive* env, float x1, float y1) {
    GridMap* grid_map = env->grid_map;
    if (!isfinite(x1) || !isfinite(y1) ||
            grid_map->grid_cols <= 0 || grid_map->grid_rows <= 0 ||
            grid_map->top_left_x >= grid_map->bottom_right_x ||
            grid_map->bottom_right_y >= grid_map->top_left_y) {
        return -1;  // Invalid grid coordinates
    }

    if (x1 < grid_map->top_left_x || x1 > grid_map->bottom_right_x ||
            y1 < grid_map->bottom_right_y || y1 > grid_map->top_left_y) {
        return -1;  // Return -1 for out of bounds
    }

    float relativeX = x1 - grid_map->top_left_x;  // Distance from left
    float relativeY = y1 - grid_map->bottom_right_y;  // Distance from bottom
    int gridX = (int)floorf(relativeX / GRID_CELL_SIZE);  // Column index
    int gridY = (int)floorf(relativeY / GRID_CELL_SIZE);  // Row index

    // The maximum map coordinate is inclusive. When the map extent is an
    // exact multiple of the cell size it lies on the outer edge of the final
    // cell rather than in a new cell.
    if (gridX == grid_map->grid_cols) gridX--;
    if (gridY == grid_map->grid_rows) gridY--;
    if (gridX < 0 || gridX >= grid_map->grid_cols ||
            gridY < 0 || gridY >= grid_map->grid_rows) {
        return -1;
    }

    int index = (gridY*grid_map->grid_cols) + gridX;
    return index;
}

void add_entity_to_grid(Drive* env, int grid_index, int entity_idx, int geometry_idx, int* cell_entities_insert_index){
    int grid_cell_count = env->grid_map->grid_cols * env->grid_map->grid_rows;
    if(grid_index < 0 || grid_index >= grid_cell_count){
        return;
    }

    int count = cell_entities_insert_index[grid_index];
    if(count >= env->grid_map->cell_entities_count[grid_index]) {
        printf("Error: Exceeded precomputed entity count for grid cell %d. Current count: %d, Max count(Precomputed): %d\n", grid_index, count, env->grid_map->cell_entities_count[grid_index]);
        return;
    }

    env->grid_map->cells[grid_index][count].entity_idx = entity_idx;
    env->grid_map->cells[grid_index][count].geometry_idx = geometry_idx;
    const StaticRoadEntity* road = &env->static_road_entities[entity_idx];
    RoadObservationSegment* seg = &env->grid_map->observation_segments[
        env->grid_map->observation_offsets[grid_index] + count];
    float end_x = road->traj_x[geometry_idx + 1], end_y = road->traj_y[geometry_idx + 1];
    seg->mid_x = (road->traj_x[geometry_idx] + end_x) * 0.5f;
    seg->mid_y = (road->traj_y[geometry_idx] + end_y) * 0.5f;
    float dx = end_x - seg->mid_x, dy = end_y - seg->mid_y;
    float len = sqrtf(dx * dx + dy * dy);
    seg->length = len / MAX_ROAD_SEGMENT_LENGTH;
    seg->dir_x = len > 0 ? dx / len : dx;
    seg->dir_y = len > 0 ? dy / len : dy;
    seg->type_feature = road->type - 4.0f;
    seg->attribute = road->type == ROAD_LANE ? road_speed_limit(road) / MAX_SPEED : 0.0f;
    seg->road_idx = entity_idx;
    LaneProjectionSegment* projection =
        &env->grid_map->projection_segments[env->grid_map->observation_offsets[grid_index] + count];
    projection->road = road->type == ROAD_LANE ? entity_idx : -1;
    if (road->type == ROAD_LANE) {
        projection->segment = geometry_idx;
        projection->x = road->traj_x[geometry_idx];
        projection->y = road->traj_y[geometry_idx];
        projection->dx = end_x - projection->x;
        projection->dy = end_y - projection->y;
        projection->length_squared = projection->dx * projection->dx + projection->dy * projection->dy;
        projection->length = sqrtf(projection->length_squared);
    }
    cell_entities_insert_index[grid_index] = count + 1;
}


void init_topology_graph(Drive* env){
    // Count ROAD_LANE entities
    int road_lane_count = 0;
    for(int i = 0; i < env->num_roads; i++){
        if(env->static_road_entities[i].type == ROAD_LANE){
            road_lane_count++;
        }
    }

    if(road_lane_count == 0){
        env->topology_graph = NULL;
        return;
    }

    // Graph vertices use road-local indices (only ROAD_LANE vertices have edges).
    env->topology_graph = createGraph(env->num_roads);

    // Connect ROAD_LANE entities based on geometric connectivity
    for(int i = 0; i < env->num_roads; i++){
        if(env->static_road_entities[i].type != ROAD_LANE) continue;

        const StaticRoadEntity* lane_i = &env->static_road_entities[i];
        if(lane_i->array_size < 2) continue; // Need at least 2 points

        // Get end point of current lane
        float end_x = lane_i->traj_x[lane_i->array_size - 1];
        float end_y = lane_i->traj_y[lane_i->array_size - 1];
        int previous = lane_i->array_size - 2;
        while (previous >= 0 && hypotf(end_x - lane_i->traj_x[previous],
                                      end_y - lane_i->traj_y[previous]) < 1e-5f) previous--;
        if (previous < 0) continue;
        float end_vector_x = end_x - lane_i->traj_x[previous];
        float end_vector_y = end_y - lane_i->traj_y[previous];
        float end_heading = atan2f(end_vector_y, end_vector_x);

        // Prepending in reverse order keeps the first branch deterministic by
        // road index, independent of actor count.
        for(int j = env->num_roads - 1; j >= 0; j--){
            if(i == j || env->static_road_entities[j].type != ROAD_LANE) continue;

            const StaticRoadEntity* lane_j = &env->static_road_entities[j];
            if(lane_j->array_size < 2) continue;

            // Get start point of potential next lane
            float start_x = lane_j->traj_x[0];
            float start_y = lane_j->traj_y[0];
            // Endpoints must coincide within 1 cm. Reject before computing
            // tangents, since almost all lane pairs are spatially unrelated.
            if (hypotf(end_x - start_x, end_y - start_y) >= 0.01f) continue;
            int next = 1;
            while (next < lane_j->array_size && hypotf(lane_j->traj_x[next] - start_x,
                                                      lane_j->traj_y[next] - start_y) < 1e-5f) next++;
            if (next == lane_j->array_size) continue;
            float start_vector_x = lane_j->traj_x[next] - start_x;
            float start_vector_y = lane_j->traj_y[next] - start_y;
            float start_heading = atan2f(start_vector_y, start_vector_x);

            float heading_diff = fabsf(remainderf(end_heading - start_heading, 2.0f * PI));

            // Allow bends at a join, but reject a lane pointing back at us.
            if(heading_diff <= PI / 2.0f){
                // Add directed edge from i to j (lane i connects to lane j)
                struct AdjListNode* node = newAdjListNode(j);
                node->next = env->topology_graph->array[i];
                env->topology_graph->array[i] = node;
            }
        }
    }
}

void init_grid_map(Drive* env){
    // Allocate memory for the grid map structure
    env->grid_map = (GridMap*)calloc(1, sizeof(GridMap));

    // Find top left and bottom right points of the map
    float top_left_x = 0.0f;
    float top_left_y = 0.0f;
    float bottom_right_x = 0.0f;
    float bottom_right_y = 0.0f;
    int first_valid_point = 0;
    for(int i = 0; i < env->num_roads; i++){
        if(grid_map_entity_type(env->static_road_entities[i].type)){
            // Check all points in the trajectory for road elements
            const StaticRoadEntity* e = &env->static_road_entities[i];
            for(int j = 0; j < e->array_size; j++){
                if(!isfinite(e->traj_x[j]) || !isfinite(e->traj_y[j])) continue;
                if(e->traj_x[j] == INVALID_POSITION) continue;
                if(e->traj_y[j] == INVALID_POSITION) continue;
                if(!first_valid_point) {
                    top_left_x = bottom_right_x = e->traj_x[j];
                    top_left_y = bottom_right_y = e->traj_y[j];
                    first_valid_point = true;
                    continue;
                }
                if(e->traj_x[j] < top_left_x) top_left_x = e->traj_x[j];
                if(e->traj_x[j] > bottom_right_x) bottom_right_x = e->traj_x[j];
                if(e->traj_y[j] > top_left_y) top_left_y = e->traj_y[j];
                if(e->traj_y[j] < bottom_right_y) bottom_right_y = e->traj_y[j];
            }
        }
    }

    // Empty maps have an empty grid; straight roads still need one cell on
    // their zero-width axis. This also avoids zero-sized grid allocations.
    if (!first_valid_point) return;
    if (top_left_x == bottom_right_x) bottom_right_x += GRID_CELL_SIZE;
    if (bottom_right_y == top_left_y) top_left_y += GRID_CELL_SIZE;

    env->grid_map->top_left_x = top_left_x;
    env->grid_map->top_left_y = top_left_y;
    env->grid_map->bottom_right_x = bottom_right_x;
    env->grid_map->bottom_right_y = bottom_right_y;
    env->grid_map->cell_size_x = GRID_CELL_SIZE;
    env->grid_map->cell_size_y = GRID_CELL_SIZE;

    // Calculate grid dimensions
    float grid_width = bottom_right_x - top_left_x;
    float grid_height = top_left_y - bottom_right_y;
    env->grid_map->grid_cols = ceil(grid_width / GRID_CELL_SIZE);
    env->grid_map->grid_rows = ceil(grid_height / GRID_CELL_SIZE);
    int grid_cell_count = env->grid_map->grid_cols*env->grid_map->grid_rows;
    env->grid_map->cells = (GridMapEntity**)calloc(grid_cell_count, sizeof(GridMapEntity*));
    env->grid_map->cell_entities_count = (int*)calloc(grid_cell_count, sizeof(int));

    // Calculate number of entities in each grid cell
    for(int i = 0; i < env->num_roads; i++){
        if(grid_map_entity_type(env->static_road_entities[i].type)){
            for(int j = 0; j < env->static_road_entities[i].array_size - 1; j++){
                float x_center = (env->static_road_entities[i].traj_x[j] + env->static_road_entities[i].traj_x[j+1]) / 2;
                float y_center = (env->static_road_entities[i].traj_y[j] + env->static_road_entities[i].traj_y[j+1]) / 2;
                int grid_index = getGridIndex(env, x_center, y_center);
                if (grid_index < 0 || grid_index >= grid_cell_count) continue;
                env->grid_map->cell_entities_count[grid_index]++;
            }
        }
    }
    // The shared map can cover a whole city; keep this scratch array off the stack.
    int* cell_entities_insert_index = (int*)calloc(grid_cell_count, sizeof(int));

    // Store observation geometry contiguously in the original per-cell insertion order.
    int* offsets = calloc((size_t)grid_cell_count + 1, sizeof(*offsets));
    env->grid_map->observation_offsets = offsets;
    if (!offsets) { perror("road observation offsets"); abort(); }
    for (int cell = 0; cell < grid_cell_count; cell++) {
        int count = env->grid_map->cell_entities_count[cell];
        if (count > INT_MAX - offsets[cell]) { fprintf(stderr, "Too many road segments\n"); abort(); }
        offsets[cell + 1] = offsets[cell] + count;
    }
    if (offsets[grid_cell_count] > 0) {
        env->grid_map->observation_segments = calloc(offsets[grid_cell_count], sizeof(RoadObservationSegment));
        env->grid_map->projection_segments = calloc(offsets[grid_cell_count], sizeof(LaneProjectionSegment));
        if (!env->grid_map->projection_segments || !env->grid_map->observation_segments) { perror("road observation segments"); abort(); }
    }

    // Initialize grid cells
    for(int grid_index = 0; grid_index < grid_cell_count; grid_index++){
        int count = env->grid_map->cell_entities_count[grid_index];
        if (count > 0) env->grid_map->cells[grid_index] = (GridMapEntity*)calloc(count, sizeof(GridMapEntity));
    }

    // Populate grid cells
    for(int i = 0; i < env->num_roads; i++){
        if(grid_map_entity_type(env->static_road_entities[i].type)){         // NOTE: Road edges, lines, lanes, and stop lines in grid map
            for(int j = 0; j < env->static_road_entities[i].array_size - 1; j++){
                float x_center = (env->static_road_entities[i].traj_x[j] + env->static_road_entities[i].traj_x[j+1]) / 2;
                float y_center = (env->static_road_entities[i].traj_y[j] + env->static_road_entities[i].traj_y[j+1]) / 2;
                int grid_index = getGridIndex(env, x_center, y_center);
                add_entity_to_grid(env, grid_index, i, j, cell_entities_insert_index);
            }
        }
    }
    free(cell_entities_insert_index);
}

void init_neighbor_offsets(Drive* env) {
    // Allocate memory for the offsets
    env->neighbor_offsets = (int*)calloc(env->grid_map->vision_range*env->grid_map->vision_range*2, sizeof(int));
    // neighbor offsets in a spiral pattern
    int dx[] = {1, 0, -1, 0};
    int dy[] = {0, 1, 0, -1};
    int x = 0;    // Current x offset
    int y = 0;    // Current y offset
    int dir = 0;  // Current direction (0: right, 1: up, 2: left, 3: down)
    int steps_to_take = 1; // Number of steps in current direction
    int steps_taken = 0;   // Steps taken in current direction
    int segments_completed = 0; // Count of direction segments completed
    int total = 0; // Total offsets added
    int max_offsets = env->grid_map->vision_range*env->grid_map->vision_range;
    // Start at center (0,0)
    int curr_idx = 0;
    env->neighbor_offsets[curr_idx++] = 0;  // x offset
    env->neighbor_offsets[curr_idx++] = 0;  // y offset
    total++;
    // Generate spiral pattern
    while (total < max_offsets) {
        // Move in current direction
        x += dx[dir];
        y += dy[dir];
        // Only add if within vision range bounds
        if (abs(x) <= env->grid_map->vision_range/2 && abs(y) <= env->grid_map->vision_range/2) {
            env->neighbor_offsets[curr_idx++] = x;
            env->neighbor_offsets[curr_idx++] = y;
            total++;
        }
        steps_taken++;
        // Check if we need to change direction
        if(steps_taken != steps_to_take) continue;
        steps_taken = 0;  // Reset steps taken
        dir = (dir + 1) % 4;  // Change direction (clockwise: right->up->left->down)
        segments_completed++;
        // Increase step length every two direction changes
        if (segments_completed % 2 == 0) {
            steps_to_take++;
        }
    }
}

// Compact the projection table to lanes only. A 5x5 query can now read
// at most five contiguous ranges while preserving the grid insertion order.
static void index_lane_neighborhoods(GridMap* grid) {
    int cells = grid->grid_cols * grid->grid_rows;
    if (!cells || !grid->projection_segments)
        return;
    int* offsets = malloc(((size_t)cells + 1) * sizeof(*offsets));
    if (!offsets)
        return;
    int count = 0;
    for (int cell = 0; cell < cells; cell++) {
        offsets[cell] = count;
        for (int k = grid->observation_offsets[cell]; k < grid->observation_offsets[cell + 1]; k++) {
            if (grid->projection_segments[k].road >= 0)
                grid->projection_segments[count++] = grid->projection_segments[k];
        }
    }
    offsets[cells] = count;
    if (count == 0) {
        free(grid->projection_segments);
        grid->projection_segments = NULL;
    } else {
        LaneProjectionSegment* compact = realloc(grid->projection_segments, (size_t)count * sizeof(*compact));
        if (compact)
            grid->projection_segments = compact;
    }
    grid->lane_offsets = offsets;
}

// Cache the complete spiral. A different subset can pass the visibility filters
// for each observer, so the 200-token limit applies only when writing a row.
static void index_road_neighborhoods(Drive* env) {
    GridMap* grid = env->grid_map;
    int cols = grid->grid_cols, rows = grid->grid_rows, cells = cols * rows;
    if (!cells || !grid->observation_offsets[cells])
        return;
    int* offsets = malloc(((size_t)cells + 1) * sizeof(*offsets));
    if (!offsets)
        return;
    size_t count = 0, capacity = 0;
    int16_t* indices = NULL;
    for (int cy = 0; cy < rows; cy++)
        for (int cx = 0; cx < cols; cx++) {
            int cell = cy * cols + cx;
            int near = 0;
            for (int y = cy > 0 ? cy - 1 : cy; y <= cy + 1 && y < rows; y++) {
                int first = y * cols + (cx > 0 ? cx - 1 : cx);
                int last = y * cols + (cx + 1 < cols ? cx + 1 : cx);
                near |= grid->observation_offsets[last + 1] != grid->observation_offsets[first];
            }
            // The sign encodes whether the center has an index; the absolute
            // offset is retained so the preceding center still has an endpoint.
            offsets[cell] = near ? (int)count : ~(int)count;
            if (!near)
                continue;
            int base = grid->observation_offsets[cell];
            size_t begin = count;
            for (int j = 0; j < grid->vision_range * grid->vision_range; j++) {
                int x = cx + env->neighbor_offsets[2 * j], y = cy + env->neighbor_offsets[2 * j + 1];
                if ((unsigned)x >= (unsigned)cols || (unsigned)y >= (unsigned)rows)
                    continue;
                int n = y * cols + x;
                for (int k = grid->observation_offsets[n]; k < grid->observation_offsets[n + 1]; k++) {
                    if (count == capacity) {
                        if (capacity >= INT_MAX / 2)
                            goto fallback;
                        size_t next = capacity ? capacity * 2 : 4096;
                        int16_t* resized = realloc(indices, next * sizeof(*indices));
                        if (!resized)
                            goto fallback;
                        indices = resized;
                        capacity = next;
                    }
                    int delta = k - base;
                    if (delta < INT16_MIN || delta > INT16_MAX) {
                        count = begin;
                        offsets[cell] = ~(int)begin;
                        goto next_center;
                    }
                    indices[count++] = (int16_t)delta;
                }
            }
        next_center:;
        }
    offsets[cells] = (int)count;
    grid->visible_offsets = offsets;
    int16_t* compact = count ? realloc(indices, count * sizeof(*indices)) : NULL;
    grid->visible_segments = compact ? compact : indices;
    return;
fallback:
    free(indices);
    free(offsets);
}

static void bind_virtual_stop_lines(StaticRoadMap* map);

// Takes ownership of roads and their coordinate arrays. The initial reference
// belongs to the caller; environments acquire additional references on attach.
static StaticRoadMap* create_static_road_map(StaticRoadEntity* roads, int num_roads) {
    StaticRoadMap* map = (StaticRoadMap*)calloc(1, sizeof(StaticRoadMap));
    map->ref_count = 1;
    map->entities = roads;
    map->num_roads = num_roads;
    for (int i = 0; i < num_roads; i++) {
        if (roads[i].type == TRAFFIC_LIGHT_STOP_LINE && roads[i].traffic_light_idx >= map->num_traffic_lights) {
            map->num_traffic_lights = roads[i].traffic_light_idx + 1;
        }
    }
    if (map->num_traffic_lights) bind_virtual_stop_lines(map);
    Drive builder = {0};
    builder.static_road_entities = roads;
    builder.num_roads = num_roads;
    init_grid_map(&builder);
    builder.grid_map->vision_range = 21;
    init_neighbor_offsets(&builder);
    index_lane_neighborhoods(builder.grid_map);
    index_road_neighborhoods(&builder);
    map->grid_map = builder.grid_map;
    map->neighbor_offsets = builder.neighbor_offsets;
    return map;
}

void move_expert(Drive* env, float* actions, int agent_idx){
    Entity* agent = &env->entities[agent_idx];
    agent->prev_x = agent->x;
    agent->prev_y = agent->y;
    int t = env->timestep;
    if (t < 0 || t >= agent->array_size || (agent->traj_valid && agent->traj_valid[t] == 0)) {
        if (env->dynamic_map_generation) return;
        agent->x = INVALID_POSITION;
        agent->y = INVALID_POSITION;
        agent->z = 0.0f;
        agent->vx = 0.0f;
        agent->vy = 0.0f;
        agent->vz = 0.0f;
        agent->heading = 0.0f;
        agent->heading_x = 1.0f;
        agent->heading_y = 0.0f;
        return;
    }
    agent->x = agent->traj_x[t];
    agent->y = agent->traj_y[t];
    agent->z = agent->traj_z[t];
    agent->vx = agent->traj_vx[t];
    agent->vy = agent->traj_vy[t];
    agent->vz = agent->traj_vz[t];
    agent->heading = agent->traj_heading[t];
    agent->heading_x = cosf(agent->heading);
    agent->heading_y = sinf(agent->heading);
}

bool check_line_intersection(float p1[2], float p2[2], float q1[2], float q2[2]) {
    if (fmax(p1[0], p2[0]) < fmin(q1[0], q2[0]) || fmin(p1[0], p2[0]) > fmax(q1[0], q2[0]) ||
        fmax(p1[1], p2[1]) < fmin(q1[1], q2[1]) || fmin(p1[1], p2[1]) > fmax(q1[1], q2[1]))
        return false;

    // Calculate vectors
    float dx1 = p2[0] - p1[0];
    float dy1 = p2[1] - p1[1];
    float dx2 = q2[0] - q1[0];
    float dy2 = q2[1] - q1[1];

    // Calculate cross products
    float cross = dx1 * dy2 - dy1 * dx2;

    // If lines are parallel
    if (cross == 0) return false;

    // Calculate relative vectors between start points
    float dx3 = p1[0] - q1[0];
    float dy3 = p1[1] - q1[1];

    // Calculate parameters for intersection point
    float s = (dx1 * dy3 - dy1 * dx3) / cross;
    float t = (dx2 * dy3 - dy2 * dx3) / cross;

    // Check if intersection point lies within both line segments
    return (s >= 0 && s <= 1 && t >= 0 && t <= 1);
}

int checkNeighbors(Drive* env, float x, float y, GridMapEntity* entity_list, int max_size, const int (*local_offsets)[2], int offset_size) {
    // Get the grid index for the given position (x, y)
    int index = getGridIndex(env, x, y);
    if (index == -1) return 0;  // Return 0 size if position invalid
    // Calculate 2D grid coordinates
    int cellsX = env->grid_map->grid_cols;
    int gridX = index % cellsX;
    int gridY = index / cellsX;
    int entity_list_count = 0;
    // Fill the provided array
    for (int i = 0; i < offset_size; i++) {
        int nx = gridX + local_offsets[i][0];
        int ny = gridY + local_offsets[i][1];
        // Ensure the neighbor is within grid bounds
        if(nx < 0 || nx >= env->grid_map->grid_cols || ny < 0 || ny >= env->grid_map->grid_rows) continue;
        int neighborIndex = ny * env->grid_map->grid_cols + nx;
        int count = env->grid_map->cell_entities_count[neighborIndex];
        // Add entities from this cell to the list
        for (int j = 0; j < count && entity_list_count < max_size; j++) {
            int entityId = env->grid_map->cells[neighborIndex][j].entity_idx;
            int geometry_idx = env->grid_map->cells[neighborIndex][j].geometry_idx;
            entity_list[entity_list_count].entity_idx = entityId;
            entity_list[entity_list_count].geometry_idx = geometry_idx;
            entity_list_count += 1;
        }
    }
    return entity_list_count;
}

int check_aabb_collision(const Entity* car1, const Entity* car2) {
    // Get car corners in world space
    float cos1 = car1->heading_x;
    float sin1 = car1->heading_y;
    float cos2 = car2->heading_x;
    float sin2 = car2->heading_y;

    // Calculate half dimensions
    float half_len1 = car1->length * 0.5f;
    float half_width1 = car1->width * 0.5f;
    float half_len2 = car2->length * 0.5f;
    float half_width2 = car2->width * 0.5f;

#if defined(__SSE2__)
    __m128 x[2], y[2];
    const Entity* cars[2] = {car1, car2};
    for (int k = 0; k < 2; k++) {
        const Entity* e = cars[k];
        float l = e->length * 0.5f, w = e->width * 0.5f;
        __m128 longitudinal = _mm_setr_ps(l, l, -l, -l);
        __m128 lateral = _mm_setr_ps(w, -w, w, -w);
        __m128 c = _mm_set1_ps(e->heading_x), sn = _mm_set1_ps(e->heading_y);
        x[k] = _mm_add_ps(_mm_set1_ps(e->x), _mm_sub_ps(_mm_mul_ps(longitudinal, c), _mm_mul_ps(lateral, sn)));
        y[k] = _mm_add_ps(_mm_set1_ps(e->y), _mm_add_ps(_mm_mul_ps(longitudinal, sn), _mm_mul_ps(lateral, c)));
    }
    const float dirs[4][2] = {{cos1, sin1}, {-sin1, cos1}, {cos2, sin2}, {-sin2, cos2}};
    for (int axis = 0; axis < 4; axis++) {
        __m128 ax = _mm_set1_ps(dirs[axis][0]), ay = _mm_set1_ps(dirs[axis][1]);
        __m128 a = _mm_add_ps(_mm_mul_ps(x[0], ax), _mm_mul_ps(y[0], ay));
        __m128 b = _mm_add_ps(_mm_mul_ps(x[1], ax), _mm_mul_ps(y[1], ay));
        if (_mm_movemask_ps(_mm_cmpunord_ps(a, b)))
            goto scalar_sat;
        __m128 lo = _mm_min_ps(a, _mm_movehl_ps(a, a)), hi = _mm_max_ps(a, _mm_movehl_ps(a, a));
        lo = _mm_min_ss(lo, _mm_shuffle_ps(lo, lo, 1));
        hi = _mm_max_ss(hi, _mm_shuffle_ps(hi, hi, 1));
        if (_mm_movemask_ps(_mm_cmplt_ps(b, _mm_shuffle_ps(lo, lo, 0))) == 15 ||
            _mm_movemask_ps(_mm_cmpgt_ps(b, _mm_shuffle_ps(hi, hi, 0))) == 15)
            return 0;
    }
    return 1;
scalar_sat:;
#endif
    // Calculate car1's corners in world space
    float car1_corners[4][2] = {
        {car1->x + (half_len1 * cos1 - half_width1 * sin1), car1->y + (half_len1 * sin1 + half_width1 * cos1)},
        {car1->x + (half_len1 * cos1 + half_width1 * sin1), car1->y + (half_len1 * sin1 - half_width1 * cos1)},
        {car1->x + (-half_len1 * cos1 - half_width1 * sin1), car1->y + (-half_len1 * sin1 + half_width1 * cos1)},
        {car1->x + (-half_len1 * cos1 + half_width1 * sin1), car1->y + (-half_len1 * sin1 - half_width1 * cos1)}
    };

    // Calculate car2's corners in world space
    float car2_corners[4][2] = {
        {car2->x + (half_len2 * cos2 - half_width2 * sin2), car2->y + (half_len2 * sin2 + half_width2 * cos2)},
        {car2->x + (half_len2 * cos2 + half_width2 * sin2), car2->y + (half_len2 * sin2 - half_width2 * cos2)},
        {car2->x + (-half_len2 * cos2 - half_width2 * sin2), car2->y + (-half_len2 * sin2 + half_width2 * cos2)},
        {car2->x + (-half_len2 * cos2 + half_width2 * sin2), car2->y + (-half_len2 * sin2 - half_width2 * cos2)}
    };

    // Get the axes to check (normalized vectors perpendicular to each edge)
    float axes[4][2] = {
        {cos1, sin1},           // Car1's length axis
        {-sin1, cos1},          // Car1's width axis
        {cos2, sin2},           // Car2's length axis
        {-sin2, cos2}           // Car2's width axis
    };

    // Check each axis
    for(int i = 0; i < 4; i++) {
        float min1 = INFINITY, max1 = -INFINITY;
        float min2 = INFINITY, max2 = -INFINITY;

        // Project car1's corners onto the axis
        for(int j = 0; j < 4; j++) {
            float proj = car1_corners[j][0] * axes[i][0] + car1_corners[j][1] * axes[i][1];
            min1 = fminf(min1, proj);
            max1 = fmaxf(max1, proj);
        }

        // Project car2's corners onto the axis
        for(int j = 0; j < 4; j++) {
            float proj = car2_corners[j][0] * axes[i][0] + car2_corners[j][1] * axes[i][1];
            min2 = fminf(min2, proj);
            max2 = fmaxf(max2, proj);
        }

        // If there's a gap on this axis, the boxes don't intersect
        if(max1 < min2 || min1 > max2) {
            return 0;  // No collision
        }
    }

    // If we get here, there's no separating axis, so the boxes intersect
    return 1;  // Collision
}

typedef struct {
    float x, y;
    float heading_x, heading_y;
} TTCPose;

static inline float trajectory_norm(float x, float y) {
#if defined(__x86_64__) && defined(__GLIBC_PREREQ)
#if __GLIBC_PREREQ(2, 35)
    // glibc's finite binary32 hypot widens both operands before squaring.
    // Retain libm's exceptional-input handling outside the normal map range.
    if (fabsf(x) < 1e15f && fabsf(y) < 1e15f) {
        double dx = x, dy = y;
        return (float)sqrt(dx * dx + dy * dy);
    }
#endif
#endif
    return hypotf(x, y);
}

static int ttc_prediction_steps(const Drive* env, float horizon) {
    assert(isfinite(env->dt) && env->dt > 0.0f);
    return (int)ceilf(horizon / env->dt);
}

static float trajectory_lane_distance(const Entity* vehicle, const StaticRoadEntity* lane,
        int segment, float heading_penalty, float* fraction) {
    float dx = lane->traj_x[segment + 1] - lane->traj_x[segment];
    float dy = lane->traj_y[segment + 1] - lane->traj_y[segment];
    float length_squared = dx * dx + dy * dy;
    if (length_squared < 1e-8f) return INFINITY;
    float rx = vehicle->x - lane->traj_x[segment];
    float ry = vehicle->y - lane->traj_y[segment];
    *fraction = clip((rx * dx + ry * dy) / length_squared, 0.0f, 1.0f);
    float distance = hypotf(rx - *fraction * dx, ry - *fraction * dy);
    float heading_dot = (vehicle->heading_x * dx + vehicle->heading_y * dy) / sqrtf(length_squared);
    return heading_dot < 0.8660254f ? distance + heading_penalty : distance; // 30 degrees.
}

// Match the lane-distance and heading preference used by compute_agent_metrics.
// Query current geometry so background/expert cars need no reward-metric update.
static void ttc_lane_candidate(const Entity* vehicle, const StaticRoadEntity* lane,
        int segment, int lane_idx, float* best_distance, int* best_lane,
        int* best_segment, float* best_fraction, const Graph* branch_graph) {
    if (lane->type != ROAD_LANE) return;
    float fraction = 0;
    float distance = trajectory_lane_distance(vehicle, lane, segment, 3.0f, &fraction);
    // At the exact fork, starting on its incoming lane preserves every turn.
    if (distance < *best_distance || (branch_graph && distance == *best_distance &&
        fraction == 1 && segment + 2 == lane->array_size &&
        branch_graph->array[lane_idx] && branch_graph->array[lane_idx]->next)) {
        *best_distance = distance;
        *best_lane = lane_idx;
        *best_segment = segment;
        *best_fraction = fraction;
    }
}

static int trajectory_start_lane(Drive* env, const Entity* vehicle, int* segment, float* fraction, const Graph* branch_graph) {
    int lane_idx = -1;
    float best_distance = INFINITY;
    if (env->grid_map && env->grid_map->lane_offsets) {
        const GridMap* grid = env->grid_map;
        int cell = getGridIndex(env, vehicle->x, vehicle->y);
        if (cell < 0)
            return -1;
        int cols = grid->grid_cols, cx = cell % cols, cy = cell / cols;
        int x0 = cx > 1 ? cx - 2 : 0, x1 = cx + 3 < cols ? cx + 3 : cols;
        int budget = MAX_ENTITIES_PER_CELL * 25;
        for (int y = cy > 1 ? cy - 2 : 0; y <= cy + 2 && y < grid->grid_rows; y++) {
            int first = y * cols + x0, last = y * cols + x1;
            int size = grid->observation_offsets[last] - grid->observation_offsets[first];
            // Crowded rows may exhaust the original cap partway through a cell.
            if (size > budget)
                goto scan_capped_grid;
            budget -= size;
            for (int i = grid->lane_offsets[first]; i < grid->lane_offsets[last]; i++) {
                const LaneProjectionSegment* lane = &grid->projection_segments[i];
                if (lane->length_squared < 1e-8f)
                    continue;
                float rx = vehicle->x - lane->x, ry = vehicle->y - lane->y;
                float f = clip((rx * lane->dx + ry * lane->dy) / lane->length_squared, 0.0f, 1.0f);
                float dx = rx - f * lane->dx, dy = ry - f * lane->dy;
                float limit = best_distance;
                if (fabsf(dx) > limit || fabsf(dy) > limit)
                    continue;
                float dot = (vehicle->heading_x * lane->dx + vehicle->heading_y * lane->dy) / lane->length;
                if (dot < 0.8660254f && limit < 3.0f)
                    continue;
                float d = trajectory_norm(dx, dy);
                if (dot < 0.8660254f)
                    d += 3.0f;
                if (d < best_distance ||
                    (branch_graph && d == best_distance && f == 1 &&
                     lane->segment + 2 == env->static_road_entities[lane->road].array_size &&
                     branch_graph->array[lane->road] && branch_graph->array[lane->road]->next)) {
                    best_distance = d;
                    lane_idx = lane->road;
                    *segment = lane->segment;
                    *fraction = f;
                }
            }
        }
        return best_distance <= 4.0f ? lane_idx : -1;
    }
scan_capped_grid:
    if (env->grid_map) {
        best_distance = INFINITY;
        lane_idx = -1;
        GridMapEntity neighbors[MAX_ENTITIES_PER_CELL * 25];
        int count = checkNeighbors(env, vehicle->x, vehicle->y, neighbors,
                                  MAX_ENTITIES_PER_CELL * 25, collision_offsets, 25);
        for (int i = 0; i < count; i++) {
            int index = neighbors[i].entity_idx;
            if (index < 0 || index >= env->num_roads) continue;
            ttc_lane_candidate(vehicle, &env->static_road_entities[index], neighbors[i].geometry_idx,
                               index, &best_distance, &lane_idx, segment, fraction, branch_graph);
        }
    } else {
        for (int i = 0; i < env->num_roads; i++) {
            const StaticRoadEntity* lane = &env->static_road_entities[i];
            for (int j = 0; lane->type == ROAD_LANE && j + 1 < lane->array_size; j++)
                ttc_lane_candidate(vehicle, lane, j, i, &best_distance, &lane_idx, segment, fraction, branch_graph);
        }
    }
    return best_distance <= 4.0f ? lane_idx : -1;
}

// Attempt lane-following before allocating any work to the linear fallback.
static int predict_lane_trajectory(Drive* env, const Entity* vehicle, float horizon, int steps, TTCPose* points) {
    float speed = trajectory_norm(vehicle->vx, vehicle->vy);
    if (vehicle->type != VEHICLE || speed < 1e-6f ||
        vehicle->x == INVALID_POSITION || vehicle->y == INVALID_POSITION ||
        !isfinite(speed) || !isfinite(vehicle->x) || !isfinite(vehicle->y)) return 0;

    int segment = -1;
    float fraction = 0.0f;
    int lane_idx = trajectory_start_lane(env, vehicle, &segment, &fraction, NULL);
    if (lane_idx < 0 || vehicle->vx * vehicle->heading_x + vehicle->vy * vehicle->heading_y <= 0.0f)
        return 0;
    const StaticRoadEntity* lane = &env->static_road_entities[lane_idx];
    float dx = lane->traj_x[segment + 1] - lane->traj_x[segment];
    float dy = lane->traj_y[segment + 1] - lane->traj_y[segment];
    float length = trajectory_norm(dx, dy);
    float heading_x = dx / length, heading_y = dy / length;
    // Same 15-degree alignment tolerance as lane metrics; reversing uses CV.
    if (vehicle->heading_x * heading_x + vehicle->heading_y * heading_y < 0.9659258f)
        return 0;
    float x = lane->traj_x[segment] + fraction * dx;
    float y = lane->traj_y[segment] + fraction * dy;
    // Preserve the initial position offset and small heading error as the lane bends.
    float offset_x = vehicle->x - x, offset_y = vehicle->y - y;
    float heading_cos = vehicle->heading_x * heading_x + vehicle->heading_y * heading_y;
    float heading_sin = vehicle->heading_y * heading_x - vehicle->heading_x * heading_y;

    points[0] = (TTCPose){vehicle->x + 0.0f*vehicle->vx, vehicle->y + 0.0f*vehicle->vy, vehicle->heading_x, vehicle->heading_y};
    for (int i = 1; i <= steps; i++) {
        float time = (i - 1) * env->dt;
        float remaining = speed * ((i * env->dt < horizon ? i * env->dt : horizon) - time);
        int lane_hops = 0;
        while (remaining > 0.0f) {
            if (lane_idx >= 0 && segment + 1 >= lane->array_size) {
                int next_lane = -1;
                // Bound traversal even for a cycle of zero-length geometry.
                if (++lane_hops > env->num_roads ||
                    !getNextLanes(env->topology_graph, lane_idx, &next_lane, 1) ||
                    next_lane < 0 || next_lane >= env->num_roads ||
                    env->static_road_entities[next_lane].type != ROAD_LANE ||
                    env->static_road_entities[next_lane].array_size < 2) {
                    lane_idx = -1;
                } else {
                    lane_idx = next_lane;
                    lane = &env->static_road_entities[lane_idx];
                    // Walk the small endpoint gap too, rather than teleporting.
                    segment = -1;
                }
            }
            length = remaining;
            if (lane_idx >= 0) {
                dx = lane->traj_x[segment + 1] - x;
                dy = lane->traj_y[segment + 1] - y;
                length = trajectory_norm(dx, dy);
                if (length < 1e-5f) {
                    x = lane->traj_x[++segment];
                    y = lane->traj_y[segment];
                    continue;
                }
                heading_x = dx / length;
                heading_y = dy / length;
            }
            float distance = (length < remaining ? length : remaining);
            x += distance * heading_x;
            y += distance * heading_y;
            remaining -= distance;
            if (lane_idx >= 0 && distance >= length) {
                x = lane->traj_x[++segment];
                y = lane->traj_y[segment];
            }
        }
        points[i] = (TTCPose){x + offset_x, y + offset_y,
            heading_x * heading_cos - heading_y * heading_sin,
            heading_y * heading_cos + heading_x * heading_sin};
    }
    return 1;
}

// Includes the current pose at index 0 and one pose per simulator tick, ending
// exactly at horizon. The caller provides ttc_prediction_steps(env, horizon) + 1
// points. Follow road centerlines at constant speed, regardless of stop lines.
static void predict_vehicle_trajectory(Drive* env, const Entity* vehicle, float horizon, TTCPose* points) {
    int steps = ttc_prediction_steps(env, horizon);
    if (predict_lane_trajectory(env, vehicle, horizon, steps, points))
        return;
    for (int i = 0; i <= steps; i++) {
        float time = (i * env->dt < horizon ? i * env->dt : horizon);
        points[i] = (TTCPose){vehicle->x + time * vehicle->vx, vehicle->y + time * vehicle->vy, vehicle->heading_x,
                              vehicle->heading_y};
    }
}

static inline int vehicle_boxes_overlap(const TTCPose* a, float a_length, float a_width,
                                        const TTCPose* b, float b_length, float b_width) {
    float dx = b->x - a->x, dy = b->y - a->y;
    // Each box's heading and perpendicular are orthogonal. Retain their
    // squared norms and the original addition order at touching boundaries.
    float dot = fabsf(a->heading_x * b->heading_x + a->heading_y * b->heading_y);
    float cross = fabsf(a->heading_x * b->heading_y - a->heading_y * b->heading_x);
    float aa = a->heading_x * a->heading_x + a->heading_y * a->heading_y;
    float self_a_cross = fabsf(a->heading_x * a->heading_y - a->heading_y * a->heading_x);
    float self_b_cross = fabsf(b->heading_x * b->heading_y - b->heading_y * b->heading_x);
    float along = 0.5f * (a_length * aa + a_width * self_a_cross + b_length * dot + b_width * cross);
    if (fabsf(dx * a->heading_x + dy * a->heading_y) > along + 1e-5f)
        return 0;
    float across = 0.5f * (a_length * self_a_cross + a_width * aa + b_length * cross + b_width * dot);
    if (fabsf(-dx * a->heading_y + dy * a->heading_x) > across + 1e-5f)
        return 0;
    float bb = b->heading_x * b->heading_x + b->heading_y * b->heading_y;
    along = 0.5f * (a_length * dot + a_width * cross + b_length * bb + b_width * self_b_cross);
    if (fabsf(dx * b->heading_x + dy * b->heading_y) > along + 1e-5f)
        return 0;
    across = 0.5f * (a_length * cross + a_width * dot + b_length * self_b_cross + b_width * bb);
    if (fabsf(-dx * b->heading_y + dy * b->heading_x) > across + 1e-5f)
        return 0;
    return 1;
}

typedef struct ActorObservationGrid ActorObservationGrid;
typedef struct {
    int count;  // -1 until this agent's partners have been selected.
    int indices[MAX_VISIBLE_AGENTS - 1];
} ActorObservationPartners;

static int nearby_actor_indices(const Drive* env, const ActorObservationGrid* grid,
                                const Entity* ego, float radius, int* indices);
static const ActorObservationPartners* visible_observation_actors(Drive* env, ActorObservationGrid* grid, int agent_slot);
static int observation_actor_is_hidden(const Entity* ego, int other_idx, int timestep);

#include "priority_reward.h"

// Separating-axis test at each predicted pose, including its changing heading.
// Return the first sampled body contact, or infinity if the horizon is clear.
// Both paths must be predicted over this same horizon.
static float vehicle_time_to_collision(const Drive* env, const Entity* ego, const TTCPose* ego_path,
                                      const Entity* other, const TTCPose* other_path, float horizon) {
    int steps = ttc_prediction_steps(env, horizon);
    for (int step = 0; step <= steps; step++) {
        const TTCPose* a = &ego_path[step];
        const TTCPose* b = &other_path[step];
        if (vehicle_boxes_overlap(a, ego->length, ego->width, b, other->length, other->width))
            return fminf(step * env->dt, horizon);
    }
    return INFINITY;
}

static int vehicle_approaches_from_behind(const Entity* ego, const Entity* other) {
    // Similar headings: within 45 degrees. Also require the other center to
    // lie in the rear 90-degree cone, so crossing/side approaches still count.
    float heading_dot = ego->heading_x * other->heading_x + ego->heading_y * other->heading_y;
    float dx = other->x - ego->x, dy = other->y - ego->y;
    float longitudinal = dx * ego->heading_x + dy * ego->heading_y;
    float lateral = -dx * ego->heading_y + dy * ego->heading_x;
    return heading_dot >= 0.70710678f && longitudinal < 0.0f && fabsf(lateral) <= -longitudinal;
}

static float point_vehicle_distance_squared(float x, float y, const Entity* vehicle) {
    float dx = x - vehicle->x, dy = y - vehicle->y;
    float longitudinal = fmaxf(fabsf(dx * vehicle->heading_x + dy * vehicle->heading_y)
                               - 0.5f * vehicle->length, 0.0f);
    float lateral = fmaxf(fabsf(-dx * vehicle->heading_y + dy * vehicle->heading_x)
                          - 0.5f * vehicle->width, 0.0f);
    return longitudinal * longitudinal + lateral * lateral;
}

static float vehicle_clearance_squared(Entity* ego, Entity* other) {
    if (check_aabb_collision(ego, other)) return 0.0f;
    // For disjoint rectangles the closest pair includes a corner of at least
    // one rectangle. Check both directions for exact edge/corner clearance.
    float distance = INFINITY;
    for (int side = 0; side < 2; side++) {
        const Entity* from = side ? other : ego;
        const Entity* to = side ? ego : other;
        for (int corner = 0; corner < 4; corner++) {
            float x = offsets[corner][0] * 0.5f * from->length;
            float y = offsets[corner][1] * 0.5f * from->width;
            float world_x = from->x + x * from->heading_x - y * from->heading_y;
            float world_y = from->y + x * from->heading_y + y * from->heading_x;
            distance = fminf(distance, point_vehicle_distance_squared(world_x, world_y, to));
        }
    }
    return distance;
}

int check_lane_aligned(Entity* car, const StaticRoadEntity* lane, int geometry_idx) {
    // Validate lane geometry length
    if (!lane || lane->array_size < 2) {
        car->lane_heading_angle_diff = 0.0f;
        return 0;
    }

    // Clamp geometry index to valid segment range [0, array_size-2]
    if (geometry_idx < 0) geometry_idx = 0;
    if (geometry_idx >= lane->array_size - 1) geometry_idx = lane->array_size - 2;

    // Compute local lane segment heading
    float heading_x1, heading_y1;
    if (geometry_idx > 0) {
        heading_x1 = lane->traj_x[geometry_idx] - lane->traj_x[geometry_idx - 1];
        heading_y1 = lane->traj_y[geometry_idx] - lane->traj_y[geometry_idx - 1];
    } else {
        // For first segment, just use the forward direction
        heading_x1 = lane->traj_x[geometry_idx + 1] - lane->traj_x[geometry_idx];
        heading_y1 = lane->traj_y[geometry_idx + 1] - lane->traj_y[geometry_idx];
    }

    float heading_x2 = lane->traj_x[geometry_idx + 1] - lane->traj_x[geometry_idx];
    float heading_y2 = lane->traj_y[geometry_idx + 1] - lane->traj_y[geometry_idx];

    float heading_1 = atan2f(heading_y1, heading_x1);
    float heading_2 = atan2f(heading_y2, heading_x2);
    float heading = (heading_1 + heading_2) / 2.0f;

    // Average along the shorter arc when the two segments straddle +/- pi.
    if (fabsf(heading_1 - heading_2) > PI) heading -= copysignf(PI, heading);

    // Compute heading difference
    float car_heading = car->heading; // radians
    float heading_diff = fabsf(car_heading - heading);

    while (heading_diff >= 2.0f * M_PI) heading_diff -= 2.0f * M_PI;

    if (heading_diff > M_PI) heading_diff = 2.0f * M_PI - heading_diff;

    car->lane_heading_angle_diff = heading_diff;

    // within 15 degrees
    return (heading_diff < (M_PI / 12.0f)) ? 1 : 0;
}

float compute_lane_lateral_offset(Entity* car, const StaticRoadEntity* lane, int geometry_idx) {
    if (lane->array_size < 3) return -100.0f;

    if (geometry_idx == 0) {
        geometry_idx++;
    } else if (geometry_idx == lane->array_size - 1) {
        geometry_idx--;
    }

    float lane_dx = lane->traj_x[geometry_idx + 1] - lane->traj_x[geometry_idx - 1];
    float lane_dy = lane->traj_y[geometry_idx + 1] - lane->traj_y[geometry_idx - 1];
    float lane_len = sqrtf(lane_dx * lane_dx + lane_dy * lane_dy);
    if (lane_len < 1e-9f) return -100.0f;

    float car_dx = car->x - lane->traj_x[geometry_idx - 1];
    float car_dy = car->y - lane->traj_y[geometry_idx - 1];

    return (car_dx * lane_dy - car_dy * lane_dx) / lane_len;
}

void reset_agent_metrics(Drive* env, int agent_idx){
    Entity* agent = &env->entities[agent_idx];
    agent->metrics_array[COLLISION_IDX] = 0.0f; // vehicle collision
    agent->metrics_array[OFFROAD_IDX] = 0.0f; // offroad
    agent->metrics_array[LANE_ALIGNED_IDX] = 0.0f; // lane aligned
    agent->metrics_array[AVG_DISPLACEMENT_ERROR_IDX] = 0.0f;
    agent->metrics_array[LANE_LATERAL_OFFSET_IDX] = -100.0f;
    agent->collision_state = 0;
    agent->collided_with_agent_idx = -1;
}

float point_to_segment_distance_2d(float px, float py, float x1, float y1, float x2, float y2) {
    float dx = x2 - x1;
    float dy = y2 - y1;

    if (dx == 0 && dy == 0) {
        // The segment is a point
        return sqrtf((px - x1) * (px - x1) + (py - y1) * (py - y1));
    }

    // Calculate the t that minimizes the distance
    float t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy);

    // Clamp t to the segment
    if (t < 0) t = 0;
    else if (t > 1) t = 1;

    // Find the closest point on the segment
    float closestX = x1 + t * dx;
    float closestY = y1 + t * dy;

    // Return the distance from p to the closest point
    return sqrtf((px - closestX) * (px - closestX) + (py - closestY) * (py - closestY));
}

static int stop_line_overlaps_vehicle(const StaticRoadEntity* line, const Entity* vehicle,
                                      float x, float y, float cosine, float sine) {
    float half_length = vehicle->length * 0.5f;
    float half_width = vehicle->width * 0.5f;
    float corners[4][2];
    for (int i = 0; i < 4; i++) {
        corners[i][0] = offsets[i][0] * half_length;
        corners[i][1] = offsets[i][1] * half_width;
    }
    float start[2];
    for (int i = 0; i < line->array_size; i++) {
        float dx = line->traj_x[i] - x, dy = line->traj_y[i] - y;
        float end[2] = {dx * cosine + dy * sine, -dx * sine + dy * cosine};
        // A short segment can be wholly inside the box without crossing an edge.
        if (fabsf(end[0]) <= half_length && fabsf(end[1]) <= half_width) return 1;
        if (i > 0) {
            for (int k = 0; k < 4; k++) {
                if (check_line_intersection(corners[k], corners[(k + 1) % 4], start, end)) return 1;
            }
        }
        start[0] = end[0];
        start[1] = end[1];
    }
    return 0;
}

static bool entered_stop_line(const StaticRoadEntity* line, const Entity* agent,
                              float cosine, float sine, const float* previous_pose) {
    return stop_line_overlaps_vehicle(line, agent, agent->x, agent->y, cosine, sine) &&
           !stop_line_overlaps_vehicle(line, agent, agent->prev_x, agent->prev_y,
                                       previous_pose[2], previous_pose[3]);
}

// Read the real phase columns after yellow transitions and scripted overrides.
// A red on any movement closes the bypass, even if another movement has green.
static int virtual_stop_line_color(const Drive* env, const VirtualStopLine* line) {
    if (!env->traffic_lights_enabled || !env->traffic_light_states) return TRAFFIC_LIGHT_OFF;
    int color = TRAFFIC_LIGHT_GREEN;
    for (int i = 0; i < line->num_lights; i++) {
        int source = env->traffic_light_states[line->lights[i]].traffic_light_color;
        if (source == TRAFFIC_LIGHT_RED) return TRAFFIC_LIGHT_RED;
        if (source == TRAFFIC_LIGHT_OFF || color == TRAFFIC_LIGHT_GREEN) color = source;
    }
    return color;
}

static bool crossed_virtual_red_light(const Drive* env, const Entity* agent, float cosine, float sine,
                                      const float* previous_pose, float xmin, float xmax, float ymin, float ymax) {
    const StaticRoadMap* map = env->static_road_map;
    if (!map || !map->num_virtual_stop_lines || !env->traffic_lights_enabled) return false;

    // Lines are sorted by xmin. A divided road can put the opposing lanes
    // well outside the real bar's collision neighborhood.
    int lo = 0, hi = map->num_virtual_stop_lines;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (map->virtual_stop_lines[mid].xmin < xmin - map->max_virtual_width) lo = mid + 1;
        else hi = mid;
    }
    for (int i = lo; i < map->num_virtual_stop_lines; i++) {
        VirtualStopLine* bar = &map->virtual_stop_lines[i];
        if (bar->xmin > xmax) break;
        if (bar->xmax < xmin || bar->ymax < ymin || bar->ymin > ymax) continue;
        // The right normal points into the junction. Traffic legally exiting
        // along the opposing lane must be free to cross in the other direction.
        float nx = bar->y[1] - bar->y[0], ny = bar->x[0] - bar->x[1];
        if ((agent->x - agent->prev_x) * nx + (agent->y - agent->prev_y) * ny <= 0) continue;
        if (virtual_stop_line_color(env, bar) != TRAFFIC_LIGHT_RED) continue;
        StaticRoadEntity line = {.array_size = 2, .traj_x = bar->x, .traj_y = bar->y};
        if (entered_stop_line(&line, agent, cosine, sine, previous_pose)) return true;
    }
    return false;
}

// Evaluation-only geometry: never enters observations, collisions or rewards.
static void update_eval_traffic_light_lines(Drive* env) {
    if (env->eval_traffic_light_violation || !env->traffic_lights_enabled) return;
    for (int i = 0; i < env->num_eval_traffic_light_lines; i++) {
        EvalTrafficLightLine* hidden = &env->eval_traffic_light_lines[i];
        StaticRoadEntity line = {.array_size = 2, .traj_x = hidden->x, .traj_y = hidden->y,
                                .traffic_light_idx = hidden->traffic_light_idx};
        if (road_traffic_light_color(env, &line) != TRAFFIC_LIGHT_RED) continue;
        for (int idx = 0; idx < env->num_objects; idx++) {
            const Entity* e = &env->entities[idx];
            if (e->type != VEHICLE || (!e->active_agent && !e->mark_as_expert) ||
                e->x == INVALID_POSITION || e->prev_x == INVALID_POSITION) continue;
            int previous = (e->ego_history_head + EGO_HISTORY_CAPACITY - 1) % EGO_HISTORY_CAPACITY;
            float cosine = e->ego_history[previous][2], sine = e->ego_history[previous][3];
            if (!e->active_agent) {
                int t = env->timestep;
                if (t <= 0 || t >= e->array_size || !e->traj_valid[t - 1] || !e->traj_valid[t]) continue;
                cosine = cosf(e->traj_heading[t - 1]);
                sine = sinf(e->traj_heading[t - 1]);
            }
            if (stop_line_overlaps_vehicle(&line, e, e->x, e->y, cosf(e->heading), sinf(e->heading)) &&
                !stop_line_overlaps_vehicle(&line, e, e->prev_x, e->prev_y, cosine, sine)) {
                env->eval_traffic_light_violation = 1;
                return;
            }
        }
    }
}

float normalize_heading(float heading){
    if(heading > M_PI) heading -= 2*M_PI;
    if(heading < -M_PI) heading += 2*M_PI;
    return heading;
}

static void load_road_metrics(Drive* env, Entity* agent, RoadMetricNeighborhood* view) {
    int key = getGridIndex(env, agent->x, agent->y) + 1;
    if (view->key == key) return;
    GridMapEntity neighbors[MAX_ENTITIES_PER_CELL * 25];
    int count = checkNeighbors(env, agent->x, agent->y, neighbors, MAX_ENTITIES_PER_CELL * 25, collision_offsets, 25);
    if (view->capacity < count) {
        int capacity = count + count / 4;
        RoadMetricSegment* segments = realloc(view->segments, (size_t)capacity * sizeof(*segments));
        if (!segments) RAISE_MEMORY_ERROR();
        view->segments = segments;
        view->capacity = capacity;
    }
    view->count = 0;
    view->key = key;
    // Preserve grid order for ties and the first road edge collision.
    for (int i = 0; i < count; ++i) {
        int road = neighbors[i].entity_idx, j = neighbors[i].geometry_idx;
        if (road < 0) continue;
        const StaticRoadEntity* e = &env->static_road_entities[road];
        if (e->type != ROAD_LANE && e->type != ROAD_EDGE && e->type != TRAFFIC_LIGHT_STOP_LINE) continue;
        RoadMetricSegment* seg = &view->segments[view->count++];
        seg->type = e->type;
        seg->road = road;
        seg->segment = j;
        if (e->type == TRAFFIC_LIGHT_STOP_LINE) continue;
        seg->start[0] = e->traj_x[j];
        seg->start[1] = e->traj_y[j];
        seg->end[0] = e->traj_x[j+1];
        seg->end[1] = e->traj_y[j+1];
        if (e->type == ROAD_LANE)
            seg->heading = atan2f(seg->end[1] - seg->start[1], seg->end[0] - seg->start[0]);
    }
}

static void compute_road_metrics_cached(Drive* env, int agent_idx, RoadMetricNeighborhood* view) {
    Entity* agent = &env->entities[agent_idx];

    reset_agent_metrics(env, agent_idx);

    if(agent->x == INVALID_POSITION ) return; // invalid agent position

    // Compute displacement error
    float displacement_error = compute_displacement_error(agent, env->timestep);

    if (displacement_error > 0.0f) { // Only count valid displacements
        agent->cumulative_displacement += displacement_error;
        agent->displacement_sample_count++;

        // Compute running average
        agent->metrics_array[AVG_DISPLACEMENT_ERROR_IDX] =
            agent->cumulative_displacement / agent->displacement_sample_count;
    }

    int collided = 0;
    float half_length = agent->length/2.0f;
    float half_width = agent->width/2.0f;
    float cos_heading = cosf(agent->heading);
    float sin_heading = sinf(agent->heading);
    int previous_index = (agent->ego_history_head + EGO_HISTORY_CAPACITY - 1) % EGO_HISTORY_CAPACITY;
    const float* previous_pose = agent->ego_history[previous_index];
    float min_distance = (float)INT16_MAX;

    int closest_lane_entity_idx = -1;
    int closest_lane_geometry_idx = -1;

    float corners[4][2];
    for (int i = 0; i < 4; i++) {
        corners[i][0] = agent->x + (offsets[i][0]*half_length*cos_heading - offsets[i][1]*half_width*sin_heading);
        corners[i][1] = agent->y + (offsets[i][0]*half_length*sin_heading + offsets[i][1]*half_width*cos_heading);
    }

    float min_x = corners[0][0], max_x = min_x, min_y = corners[0][1], max_y = min_y;
    for (int k = 1; k < 4; ++k) {
        if (corners[k][0] < min_x) min_x = corners[k][0];
        if (corners[k][0] > max_x) max_x = corners[k][0];
        if (corners[k][1] < min_y) min_y = corners[k][1];
        if (corners[k][1] > max_y) max_y = corners[k][1];
    }
    load_road_metrics(env, agent, view);
    for (int i = 0; i < view->count; ++i) {
        RoadMetricSegment* seg = &view->segments[i];
        const StaticRoadEntity* entity = &env->static_road_entities[seg->road];
        float* start = seg->start;
        float* end = seg->end;
        if (seg->type == TRAFFIC_LIGHT_STOP_LINE && env->traffic_lights_enabled && road_traffic_light_color(env, entity) == TRAFFIC_LIGHT_RED) {
            // Test entry into the whole line, regardless of its previous color.
            if (entered_stop_line(entity, agent, cos_heading, sin_heading, previous_pose)) {
                collided = RED_TRAFFIC_LIGHT_CROSSED;
            }
        }

        // Check for offroad collision with road edges
        if (seg->type == ROAD_EDGE) {
            // Reject segments disjoint from all four edges before doing intersections.
            if ((start[0] < min_x && end[0] < min_x) || (start[0] > max_x && end[0] > max_x) ||
                (start[1] < min_y && end[1] < min_y) || (start[1] > max_y && end[1] > max_y)) continue;
            int geometry_idx = seg->segment;
            for (int k = 0; k < 4; k++) { // Check each edge of the bounding box
                int next = (k + 1) % 4;
                if (check_line_intersection(corners[k], corners[next], start, end)) {
                    collided = OFFROAD;
                    break;
                }
            }

            if (collided == OFFROAD) {
                float road_x = entity->traj_x[geometry_idx + 1] - entity->traj_x[geometry_idx];
                float road_y = entity->traj_y[geometry_idx + 1] - entity->traj_y[geometry_idx];
                float road_len = sqrtf(road_x * road_x + road_y * road_y);

                road_x /= road_len;
                road_y /= road_len;

                float road_agent_dot = road_x * agent->heading_x + road_y * agent->heading_y;
                if (road_agent_dot < 0) {
                    road_x *= -1;
                    road_y *= -1;
                }

                float road_normal_x = road_y;
                float road_normal_y = -road_x;
                if (road_normal_x * agent->heading_x + road_normal_y * agent->heading_y > 0) {
                    road_normal_x *= -1;
                    road_normal_y *= -1;
                }

                agent->x = agent->prev_x + road_normal_x * 0.2f;
                agent->y = agent->prev_y + road_normal_y * 0.2f;

                float speed = signed_speed(agent);
                agent->heading_x = road_x;
                agent->heading_y = road_y;
                agent->heading = normalize_heading(atan2f(road_y, road_x));
                agent->vx = speed * agent->heading_x;
                agent->vy = speed * agent->heading_y;
            }
        }

        if (collided == OFFROAD) break;

        // Find closest point on the road centerline to the agent
        if (seg->type == ROAD_LANE) {
            float dist = point_to_segment_distance_2d(agent->x, agent->y, start[0], start[1], end[0], end[1]);
            if (dist >= min_distance) continue;
            float heading_diff = fabsf(seg->heading - agent->heading);

            // Normalize heading difference to [0, pi]
            if (heading_diff > M_PI) heading_diff = 2.0f * M_PI - heading_diff;

            // Penalize if heading differs by more than 30 degrees
            if (heading_diff > (M_PI / 6.0f)) dist += 3.0f;

            if (dist < min_distance) {
                min_distance = dist;
                closest_lane_entity_idx = seg->road;
                closest_lane_geometry_idx = seg->segment;
            }
        }
    }

    if (collided == NO_COLLISION && crossed_virtual_red_light(env, agent, cos_heading, sin_heading,
                                                             previous_pose, min_x, max_x, min_y, max_y)) {
        collided = RED_TRAFFIC_LIGHT_CROSSED;
    }

    // check if aligned with closest lane and set current lane
    // 4.0m threshold: agents more than 4 meters from any lane are considered off-road
    if (min_distance > 4.0f || closest_lane_entity_idx == -1) {
        agent->metrics_array[LANE_ALIGNED_IDX] = 0.0f;
        agent->metrics_array[LANE_LATERAL_OFFSET_IDX] = -100.0f;
        agent->current_lane_idx = -1;
    } else {
        agent->current_lane_idx = closest_lane_entity_idx;

        int lane_aligned = check_lane_aligned(agent, &env->static_road_entities[closest_lane_entity_idx], closest_lane_geometry_idx);
        agent->metrics_array[LANE_ALIGNED_IDX] = lane_aligned;
        agent->metrics_array[LANE_LATERAL_OFFSET_IDX] = compute_lane_lateral_offset(agent, &env->static_road_entities[closest_lane_entity_idx], closest_lane_geometry_idx);
    }

    agent->collision_state = collided;
}

static void compute_road_metrics(Drive* env, int agent_idx, int slot) {
    if (slot >= 0 && env->observation_neighborhoods) {
        compute_road_metrics_cached(env, agent_idx, &env->observation_neighborhoods[slot].metrics);
    } else {
        RoadMetricNeighborhood scratch = {0};
        compute_road_metrics_cached(env, agent_idx, &scratch);
        free(scratch.segments);
    }
}

int valid_active_agent(Drive* env, int agent_idx){
    if (env->entities[agent_idx].type != VEHICLE && !env->control_non_vehicles) return 0;
    if (env->entities[agent_idx].traj_valid[env->init_steps] != 1) return 0;
    float cos_heading = cosf(env->entities[agent_idx].traj_heading[0]);
    float sin_heading = sinf(env->entities[agent_idx].traj_heading[0]);
    float goal_x = env->entities[agent_idx].goal_position_x - env->entities[agent_idx].traj_x[0];
    float goal_y = env->entities[agent_idx].goal_position_y - env->entities[agent_idx].traj_y[0];
    // Rotate to ego vehicle's frame
    float rel_goal_x = goal_x*cos_heading + goal_y*sin_heading;
    float rel_goal_y = -goal_x*sin_heading + goal_y*cos_heading;
    float distance_to_goal = relative_distance_2d(0, 0, rel_goal_x, rel_goal_y);
    if(distance_to_goal >= MIN_DISTANCE_TO_GOAL && env->entities[agent_idx].mark_as_expert == 0 && env->active_agent_count < env->num_agents){
        return distance_to_goal;
    }
    return 0;
}

void set_active_agents(Drive* env){
    const char* map_name = env->map_name ? env->map_name : "(unset-map)";

    int capacity = env->num_agents;
    if (capacity < 0) {
        capacity = 0;
    } else if (capacity > MAX_AGENTS) {
        capacity = MAX_AGENTS;
    }

    env->active_agent_count = 0;
    env->static_car_count = 0;
    env->num_controllable_agents = 1;
    env->expert_static_car_count = 0;
    int active_agent_indices[MAX_AGENTS];
    int static_car_indices[MAX_AGENTS];
    int expert_static_car_indices[MAX_AGENTS];

    if (env->control_all_agents == 1) {
        SelectionBuckets b;
        scan_vehicles_initial(env, &b, 1);

        int desired = b.candidates_count;
        if (desired > MAX_AGENTS) desired = MAX_AGENTS;
        if (desired > capacity) desired = capacity;

        if (desired <= 0) {
            goto legacy_select;
        }

        if (!env->deterministic_agent_selection) {
            fisher_yates_shuffle(b.candidates, b.candidates_count);
        }

        for (int k = 0; k < desired; k++) {
            active_agent_indices[env->active_agent_count++] = b.candidates[k];
            env->entities[b.candidates[k]].active_agent = 1;
        }
        for (int i = 0; i < b.statics_count && env->static_car_count < MAX_AGENTS; i++) {
            static_car_indices[env->static_car_count++] = b.statics[i];
        }
        for (int k = desired; k < b.candidates_count && env->static_car_count < MAX_AGENTS; k++) {
            static_car_indices[env->static_car_count++] = b.candidates[k];
            env->entities[b.candidates[k]].active_agent = 0;
        }

        goto finalize;
    } else if (env->policy_agents_per_env > 0) {
        SelectionBuckets b;
        scan_vehicles_initial(env, &b, 0);

        int desired = env->policy_agents_per_env;
        if (desired > MAX_AGENTS) desired = MAX_AGENTS;
        if (desired > b.candidates_count) desired = b.candidates_count;
        if (desired > capacity) desired = capacity;

        if (!env->deterministic_agent_selection) {
            fisher_yates_shuffle(b.candidates, b.candidates_count);
        }
        if (desired > 0) {
            for (int k = 0; k < desired; k++) {
                active_agent_indices[env->active_agent_count++] = b.candidates[k];
                env->entities[b.candidates[k]].active_agent = 1;
            }
            for (int k = desired; k < b.candidates_count; k++) {
                int idx = b.candidates[k];
                if (env->expert_static_car_count < MAX_AGENTS) {
                    expert_static_car_indices[env->expert_static_car_count++] = idx;
                }
                if (env->static_car_count < MAX_AGENTS) {
                    static_car_indices[env->static_car_count++] = idx;
                }
                env->entities[idx].mark_as_expert = 1;
                env->entities[idx].active_agent = 0;
            }
            for (int k = 0; k < b.forced_experts_count; k++) {
                int idx = b.forced_experts[k];
                if (env->expert_static_car_count < MAX_AGENTS) {
                    expert_static_car_indices[env->expert_static_car_count++] = idx;
                }
                if (env->static_car_count < MAX_AGENTS) {
                    static_car_indices[env->static_car_count++] = idx;
                }
            }
            for (int i = 0; i < b.statics_count && env->static_car_count < MAX_AGENTS; i++) {
                static_car_indices[env->static_car_count++] = b.statics[i];
            }

            goto finalize;
        } else {
            int picked = -1;
            for (int i = 0; i < env->num_objects; i++) {
                if (env->entities[i].type != VEHICLE) continue;
                if (env->entities[i].traj_valid && env->entities[i].traj_valid[env->init_steps] == 1) { picked = i; break; }
            }
            if (picked == -1) {
                for (int i = 0; i < env->num_objects; i++) { if (env->entities[i].type == VEHICLE) { picked = i; break; } }
            }
            if (picked != -1) {
                active_agent_indices[env->active_agent_count++] = picked;
                env->entities[picked].active_agent = 1;

                for (int i = 0; i < env->num_objects; i++) {
                    if (i == picked) continue;
                    if (env->entities[i].type == VEHICLE) {
                        if (env->static_car_count < MAX_AGENTS) {
                            static_car_indices[env->static_car_count++] = i;
                        }
                        if (env->expert_static_car_count < MAX_AGENTS) {
                            expert_static_car_indices[env->expert_static_car_count++] = i;
                        }
                        env->entities[i].active_agent = 0;
                        env->entities[i].mark_as_expert = 1;
                    }
                }

                goto finalize;
            }
        }
    }

legacy_select:
    if(env->num_agents == 0){
        env->num_agents = MAX_AGENTS;
    }
    int first_agent_id = env->num_objects-1;
    float distance_to_goal = valid_active_agent(env, first_agent_id);
    int first_agent_selected = distance_to_goal > 0;
    if(distance_to_goal){
        env->active_agent_count = 1;
        active_agent_indices[0] = first_agent_id;
        env->entities[first_agent_id].active_agent = 1;
        env->num_controllable_agents = 1;
    } else {
        env->active_agent_count = 0;
        env->num_controllable_agents = 0;
    }
    for(int i = 0; i < env->num_objects && env->num_controllable_agents < MAX_AGENTS; i++){
        // The last actor is selected first only when it is policy-eligible.
        // Otherwise include it here, particularly when it is an expert pedestrian.
        if (i == first_agent_id && first_agent_selected) continue;

        // Check if the entity type is controllable
        int is_type_controllable;
        if (env->control_non_vehicles) {
            is_type_controllable = (env->entities[i].type == VEHICLE) ||
                                   (env->entities[i].type == PEDESTRIAN) ||
                                   (env->entities[i].type == CYCLIST);
        } else {
            is_type_controllable = (env->entities[i].type == VEHICLE);
        }

        if(!is_type_controllable) continue;

        env->num_controllable_agents++;

        // Return current distance to goal if agent meets other conditions
        float distance_to_goal = valid_active_agent(env, i);
        if(distance_to_goal > 0){
            active_agent_indices[env->active_agent_count] = i;
            env->active_agent_count++;
            env->entities[i].active_agent = 1;
        } else {
            static_car_indices[env->static_car_count] = i;
            env->static_car_count++;
            env->entities[i].active_agent = 0;
            if(env->entities[i].mark_as_expert == 1 || (distance_to_goal >=2.0f && env->active_agent_count == env->num_agents)){
                expert_static_car_indices[env->expert_static_car_count] = i;
                env->expert_static_car_count++;
                env->entities[i].mark_as_expert = 1;
            }
        }
    }
finalize: {
    // Excluding pedestrians/cyclists from policy control must not remove them
    // from the simulation. Keep their trajectories in every selection mode.
    unsigned char* registered = (unsigned char*)calloc(env->num_objects, sizeof(unsigned char));
    for (int i = 0; i < env->active_agent_count; i++) registered[active_agent_indices[i]] = 1;
    for (int i = 0; i < env->static_car_count; i++) registered[static_car_indices[i]] = 1;
    for (int i = 0; i < env->num_objects &&
                    env->active_agent_count + env->static_car_count < MAX_AGENTS; i++) {
        Entity* e = &env->entities[i];
        if (registered[i] || (e->type != PEDESTRIAN && e->type != CYCLIST)) continue;
        static_car_indices[env->static_car_count++] = i;
        expert_static_car_indices[env->expert_static_car_count++] = i;
        e->active_agent = 0;
        e->mark_as_expert = 1;
    }
    free(registered);
}
    // Publish the completed actor lists for rendering, observations and physics.
    env->active_agent_indices = (int*)malloc(env->active_agent_count * sizeof(int));
    env->static_car_indices = (int*)malloc(env->static_car_count * sizeof(int));
    env->expert_static_car_indices = (int*)malloc(env->expert_static_car_count * sizeof(int));
    for(int i=0;i<env->active_agent_count;i++){
        env->active_agent_indices[i] = active_agent_indices[i];
    };
    for(int i=0;i<env->static_car_count;i++){
        env->static_car_indices[i] = static_car_indices[i];

    }
    for(int i=0;i<env->expert_static_car_count;i++){
        env->expert_static_car_indices[i] = expert_static_car_indices[i];
    }
    // Collision and partner-observation loops visit active actors, then static
    // actors. Explicit selection modes must publish the same total as legacy mode.
    env->num_controllable_agents = env->active_agent_count + env->static_car_count;
    if (env->logs_capacity > 0 && env->active_agent_count > env->logs_capacity) {
        fprintf(stderr,
                "[set_active_agents] ERROR map=%s active=%d exceeds logs_capacity=%d\n",
                map_name,
                env->active_agent_count,
                env->logs_capacity);
        assert(env->active_agent_count <= env->logs_capacity);
    }
    return;
}

void init_goal_positions(Drive* env){
    for(int x = 0;x<env->active_agent_count; x++){
        int agent_idx = env->active_agent_indices[x];
        env->entities[agent_idx].init_goal_x = env->entities[agent_idx].goal_position_x;
        env->entities[agent_idx].init_goal_y = env->entities[agent_idx].goal_position_y;
    }
}

// Older Tartu binaries have local light ordinals only. Recover the OSM ID
// from the stop-bar inventory, including reversed or partially cropped bars.
static int64_t legacy_traffic_light_id(const StaticRoadEntity* road) {
    if (!road->array_size) return 0;
    int end = road->array_size - 1;
    int64_t partial = 0;
    for (size_t i = 0; i < PRIORITY_BARS; i++) {
        const PriorityBar* bar = &priority_bars[i];
        bool first_a = fabsf(road->traj_x[0] - bar->ax) < .05f && fabsf(road->traj_y[0] - bar->ay) < .05f;
        bool first_b = fabsf(road->traj_x[0] - bar->bx) < .05f && fabsf(road->traj_y[0] - bar->by) < .05f;
        bool last_a = fabsf(road->traj_x[end] - bar->ax) < .05f && fabsf(road->traj_y[end] - bar->ay) < .05f;
        bool last_b = fabsf(road->traj_x[end] - bar->bx) < .05f && fabsf(road->traj_y[end] - bar->by) < .05f;
        if ((first_a && last_b) || (first_b && last_a)) return bar->osm_id;
        if (first_a || first_b || last_a || last_b) partial = partial ? -1 : bar->osm_id;
    }
    return partial > 0 ? partial : 0;
}

// Resolve OSM IDs to the map's existing light ordinals once. Each environment
// sharing this map keeps its own colors and timers for these same ordinals.
static void bind_virtual_stop_lines(StaticRoadMap* map) {
    int* ids = calloc(map->num_traffic_lights, sizeof(*ids));
    if (!ids) RAISE_MEMORY_ERROR();
    for (int i = 0; i < map->num_roads; i++) {
        const StaticRoadEntity* road = &map->entities[i];
        if (road->type != TRAFFIC_LIGHT_STOP_LINE || ids[road->traffic_light_idx]) continue;
        ids[road->traffic_light_idx] = road->stop_line_id ? road->stop_line_id : legacy_traffic_light_id(road);
    }

    enum { COUNT = sizeof(tartu_virtual_stop_lines) / sizeof(*tartu_virtual_stop_lines) };
    map->virtual_stop_lines = calloc(map->num_traffic_lights < COUNT ? map->num_traffic_lights : COUNT,
                                     sizeof(*map->virtual_stop_lines));
    if (!map->virtual_stop_lines) RAISE_MEMORY_ERROR();
    for (int i = 0; i < COUNT; i++) {
        const TartuVirtualStopLine* source = &tartu_virtual_stop_lines[i];
        VirtualStopLine line = {0};
        for (int j = 0; j < MAX_VIRTUAL_STOP_LINE_LIGHTS && source->stop_line_ids[j]; j++) {
            for (int k = 0; k < map->num_traffic_lights; k++) {
                if (ids[k] != source->stop_line_ids[j]) continue;
                line.lights[line.num_lights++] = k;
                break;
            }
        }
        if (!line.num_lights) continue;
        line.x[0] = source->ax;
        line.y[0] = source->ay;
        line.x[1] = source->bx;
        line.y[1] = source->by;
        line.xmin = fminf(source->ax, source->bx);
        line.xmax = fmaxf(source->ax, source->bx);
        line.ymin = fminf(source->ay, source->by);
        line.ymax = fmaxf(source->ay, source->by);
        map->max_virtual_width = fmaxf(map->max_virtual_width, line.xmax - line.xmin);
        map->virtual_stop_lines[map->num_virtual_stop_lines++] = line;
    }
    free(ids);
}

static void bind_traffic_light_controllers(Drive* env) {
    enum { PLAN_COUNT = sizeof(tartu_traffic_light_plans) / sizeof(tartu_traffic_light_plans[0]) };
    TrafficLightController* by_plan[PLAN_COUNT] = {0};
    env->light_controllers = calloc(env->num_traffic_lights < PLAN_COUNT ? env->num_traffic_lights : PLAN_COUNT,
                                    sizeof(*env->light_controllers));
    if (!env->light_controllers) abort();
    for (int i = 0; i < env->num_roads; i++) {
        const StaticRoadEntity* road = &env->static_road_entities[i];
        if (road->type != TRAFFIC_LIGHT_STOP_LINE) continue;
        TrafficLightState* state = &env->traffic_light_states[road->traffic_light_idx];
        if (state->controller) continue; // Multiple segments may share a light index.
        int64_t id = road->stop_line_id ? road->stop_line_id : legacy_traffic_light_id(road);
        if (!id) continue;
        for (int p = 0; p < PLAN_COUNT; p++) {
            const TrafficLightPlan* plan = &tartu_traffic_light_plans[p];
            int col = 0;
            while (plan->stop_line_ids[col] && plan->stop_line_ids[col] != id) col++;
            if (!plan->stop_line_ids[col]) continue;
            if (!by_plan[p]) {
                by_plan[p] = &env->light_controllers[env->num_light_controllers++];
                by_plan[p]->plan = plan;
                while (plan->phases[by_plan[p]->num_phases].stop_lines) by_plan[p]->num_phases++;
            }
            state->controller = by_plan[p];
            state->column = col;
            if (state->sequence) state->controller->scripted = true;
            break;
        }
    }
}

static int traffic_light_phase_ticks(float dt, bool yellow) {
    assert(dt > 0 && isfinite(dt));
    int first = (int)fmaxf(1, ceilf((yellow ? 2.0f : 6.0f) / dt));
    int last = (int)floorf((yellow ? 3.0f : 10.0f) / dt);
    return rand_int_inclusive(first, last < first ? first : last);
}

static int controller_light_color(const TrafficLightState* light) {
    const TrafficLightController* controller = light->controller;
    // Recorded schedules own their junction. Hold any unscripted approaches
    // there at red so a generated green cannot conflict with the recording.
    if (controller->scripted) return TRAFFIC_LIGHT_RED;
    const TrafficLightPhase* phases = controller->plan->phases;
    if (phases[controller->phase].stop_lines[light->column] == 'R') return TRAFFIC_LIGHT_RED;
    int next = (controller->phase + 1) % controller->num_phases;
    return controller->yellow && phases[next].stop_lines[light->column] == 'R'
        ? TRAFFIC_LIGHT_YELLOW : TRAFFIC_LIGHT_GREEN;
}

// Recorded stop lines can change independently of the generated phases.
static void apply_traffic_light_sequence(TrafficLightState* state, int timestep) {
    int frame = timestep < state->sequence_length ? timestep : state->sequence_length - 1;
    state->traffic_light_color = state->sequence[frame];
    TrafficLightController* controller = state->controller;
    if (!controller || state->traffic_light_color == TRAFFIC_LIGHT_OFF) return;
    controller->scripted_active = true;
    if (state->traffic_light_color != TRAFFIC_LIGHT_RED)
        controller->scripted_green |= 1u << state->column;
}

void init_traffic_lights(Drive* env) {
    if (!env->traffic_light_states && env->num_traffic_lights > 0) {
        env->traffic_light_states = (TrafficLightState*)calloc(env->num_traffic_lights, sizeof(TrafficLightState));
    }
    if (!env->light_controllers && env->num_traffic_lights) bind_traffic_light_controllers(env);
    env->traffic_lights_enabled = rand_int_inclusive(0, 4) > 0;
    if (env->has_traffic_light_sequences) env->traffic_lights_enabled = 1;
    for (int i = 0; i < env->num_light_controllers; i++) {
        TrafficLightController* controller = &env->light_controllers[i];
        if (controller->scripted) {
            controller->scripted_active = false;
            controller->scripted_green = 0;
            continue;
        }
        if (!env->traffic_lights_enabled) continue;
        controller->phase = rand_int_inclusive(0, controller->num_phases - 1);
        controller->yellow = false;
        controller->transition_step = env->timestep + traffic_light_phase_ticks(env->dt, false);
    }
    for (int i = 0; i < env->num_traffic_lights; i++) {
        TrafficLightState* state = &env->traffic_light_states[i];
        if (state->sequence) {
            apply_traffic_light_sequence(state, env->timestep);
            state->traffic_light_transition_in = 0;
            continue;
        }
        if (state->controller) {
            state->traffic_light_color = env->traffic_lights_enabled ? controller_light_color(state) : TRAFFIC_LIGHT_OFF;
            continue;
        }
        state->traffic_light_color = env->traffic_lights_enabled
            ? rand_int_inclusive(TRAFFIC_LIGHT_OFF, TRAFFIC_LIGHT_GREEN) : TRAFFIC_LIGHT_OFF;
        state->traffic_light_transition_in = sample_traffic_light_transition(state->traffic_light_color);
    }
}

void update_traffic_lights(Drive* env) {
    if (!env->traffic_lights_enabled) return;
    bool phase_changed = false;
    for (int i = 0; i < env->num_light_controllers; i++) {
        TrafficLightController* controller = &env->light_controllers[i];
        if (controller->scripted) {
            controller->scripted_active = false;
            controller->scripted_green = 0;
            continue;
        }
        if (env->timestep < controller->transition_step) continue;
        if (controller->yellow) controller->phase = (controller->phase + 1) % controller->num_phases;
        controller->yellow = !controller->yellow;
        controller->transition_step = env->timestep + traffic_light_phase_ticks(env->dt, controller->yellow);
        phase_changed = true;
    }
    int random_update = env->timestep != env->init_steps + 1 && env->timestep % TRAFFIC_LIGHT_UPDATE_INTERVAL == 0;
    if (!phase_changed && !env->has_traffic_light_sequences && !random_update) return;

    for (int i = 0; i < env->num_traffic_lights; i++) {
        TrafficLightState* state = &env->traffic_light_states[i];
        if (state->sequence) {
            apply_traffic_light_sequence(state, env->timestep);
            continue;
        }
        if (state->controller) {
            if (phase_changed) state->traffic_light_color = controller_light_color(state);
            continue;
        }
        if (!random_update) continue;
        if (state->traffic_light_color == TRAFFIC_LIGHT_OFF) continue;

        state->traffic_light_transition_in -= TRAFFIC_LIGHT_UPDATE_INTERVAL;
        if (state->traffic_light_transition_in > 0) continue;

        if (state->traffic_light_color == TRAFFIC_LIGHT_RED) {
            state->traffic_light_color = TRAFFIC_LIGHT_YELLOW;
        } else if (state->traffic_light_color == TRAFFIC_LIGHT_YELLOW) {
            state->traffic_light_color = rand_int_inclusive(0, 1) ? TRAFFIC_LIGHT_GREEN : TRAFFIC_LIGHT_RED;
        } else if (state->traffic_light_color == TRAFFIC_LIGHT_GREEN) {
            state->traffic_light_color = TRAFFIC_LIGHT_YELLOW;
        }

        state->traffic_light_transition_in = sample_traffic_light_transition(state->traffic_light_color);
    }
}

void init(Drive* env){
    env->human_agent_idx = 0;
    env->timestep = 0;
    if (!env->dynamic_map_generation)
        env->entities = load_map_binary(env->map_name, env);
    if (!env->static_road_map) {
        StaticRoadMap* map = create_static_road_map(env->static_road_entities, env->num_roads);
        acquire_static_road_map(env, map);
        release_static_road_map(map);
    }
    if (!env->static_road_map->topology_initialized) {
        init_topology_graph(env);
        env->static_road_map->topology_graph = env->topology_graph;
        env->static_road_map->topology_initialized = 1;
    }
    env->topology_graph = env->static_road_map->topology_graph;
    init_traffic_lights(env);
    env->logs_capacity = 0;
    set_active_agents(env);
    env->observation_neighborhoods = calloc(env->active_agent_count, sizeof(RoadObservationNeighborhood));
    env->logs_capacity = env->active_agent_count;
    set_start_position(env);
    init_priority_tracker(env);
    update_priority_tracker(env, 1, NULL);
    init_goal_positions(env);
    env->logs = (Log*)calloc(env->active_agent_count, sizeof(Log));
    env->collision_counts = (int*)calloc(COLLISION_COUNT_BUCKETS, sizeof(int));
    env->expert_collision_counts = (int*)calloc(COEFFICIENT_COUNT_BINS, sizeof(int));
    env->offroad_counts = (int*)calloc(COEFFICIENT_COUNT_BINS, sizeof(int));
    env->stop_line_counts = (int*)calloc(COEFFICIENT_COUNT_BINS, sizeof(int));
    env->comfort_violation_counts = (int*)calloc(COEFFICIENT_COUNT_BINS, sizeof(int));
    env->lane_center_offset_counts = (int*)calloc(LANE_CENTER_OFFSET_BUCKETS, sizeof(int));
    env->acceleration_action_counts = (int*)calloc(CLASSIC_ACCELERATION_ACTION_BINS, sizeof(int));
    env->steering_action_counts = (int*)calloc(CLASSIC_STEERING_ACTION_BINS, sizeof(int));
    env->speed_counts = (int*)calloc(SPEED_COUNT_BINS, sizeof(int));
}

static void saveAgentObservationsReplayToFile(Drive* env) {
    int max_obs = drive_observation_size(env);

    float (*obs)[env->export_log.capacity][max_obs] = (float(*)[env->export_log.capacity][max_obs]) env->export_log.observations;
    float (*reward_components)[env->export_log.capacity][REPLAY_REWARD_COMPONENT_COUNT] =
        (float(*)[env->export_log.capacity][REPLAY_REWARD_COMPONENT_COUNT]) env->export_log.reward_components;
    int (*action_indices)[env->export_log.capacity][REPLAY_ACTION_COMPONENT_COUNT] =
        (int(*)[env->export_log.capacity][REPLAY_ACTION_COMPONENT_COUNT]) env->export_log.action_indices;
    int exported_steps = fmin(env->timestep+1, env->export_log.capacity);
    size_t obs_count = (size_t)exported_steps * (size_t)max_obs;
    size_t uncompressed_bytes = obs_count * sizeof(float);
    if (uncompressed_bytes > INT_MAX) {
        fprintf(stderr, "obs buffer too large to compress\n");
        return;
    }
    int src_size = (int)uncompressed_bytes;
    int max_compressed = LZ4_compressBound(src_size);
    if (max_compressed <= 0) {
        fprintf(stderr, "failed to compute LZ4 compression bound\n");
        return;
    }

    size_t reward_count = (size_t)exported_steps * REPLAY_REWARD_COMPONENT_COUNT;
    size_t reward_uncompressed_bytes = reward_count * sizeof(float);
    if (reward_uncompressed_bytes > INT_MAX) {
        fprintf(stderr, "reward buffer too large to compress\n");
        return;
    }
    int reward_src_size = (int)reward_uncompressed_bytes;
    int reward_max_compressed = LZ4_compressBound(reward_src_size);
    if (reward_max_compressed <= 0) {
        fprintf(stderr, "failed to compute reward compression bound\n");
        return;
    }

    char* compressed = (char*)malloc((size_t)max_compressed);
    if (compressed == NULL) {
        fprintf(stderr, "failed to allocate compression buffer\n");
        return;
    }

    char* reward_compressed = (char*)malloc((size_t)reward_max_compressed);
    if (reward_compressed == NULL) {
        fprintf(stderr, "failed to allocate reward compression buffer\n");
        free(compressed);
        return;
    }

    for (int i = 0; i < env->export_log.num_agents; i++) {
        char file_name[256];
        sprintf(file_name, "%s/agent_%02d.bin", env->replay_dir, i);

        FILE* file = fopen(file_name, "wb");
        if (file == NULL) {
            fprintf(stderr, "failed to open replay file for writing\n");
            free(compressed);
            free(reward_compressed);
            return;
        }

        const char* src = (const char*)&obs[i][0][0];
        int compressed_size = LZ4_compress_default(src, compressed, src_size, max_compressed);
        if (compressed_size <= 0) {
            fprintf(stderr, "failed to compress agent obs\n");
            fclose(file);
            free(compressed);
            free(reward_compressed);
            return;
        }

        const char* reward_src = (const char*)&reward_components[i][0][0];
        int reward_compressed_size = LZ4_compress_default(
            reward_src, reward_compressed, reward_src_size, reward_max_compressed);
        if (reward_compressed_size <= 0) {
            fprintf(stderr, "failed to compress agent rewards\n");
            fclose(file);
            free(compressed);
            free(reward_compressed);
            return;
        }

        // File format:
        //   max_obs (int), exported_steps (int), compressed_size (int), obs LZ4 data,
        //   reward_component_count (int), reward_compressed_size (int), reward LZ4 data,
        //   action_component_count (int), action index data, priority observation index (int)
        if (fwrite(&max_obs, sizeof(int), 1, file) != 1 ||
            fwrite(&exported_steps, sizeof(int), 1, file) != 1 ||
            fwrite(&compressed_size, sizeof(int), 1, file) != 1 ||
            fwrite(compressed, 1, (size_t)compressed_size, file) != (size_t)compressed_size ||
            fwrite(&(int){REPLAY_REWARD_COMPONENT_COUNT}, sizeof(int), 1, file) != 1 ||
            fwrite(&reward_compressed_size, sizeof(int), 1, file) != 1 ||
            fwrite(reward_compressed, 1, (size_t)reward_compressed_size, file) != (size_t)reward_compressed_size ||
            fwrite(&(int){REPLAY_ACTION_COMPONENT_COUNT}, sizeof(int), 1, file) != 1 ||
            fwrite(&action_indices[i][0][0], sizeof(int),
                (size_t)exported_steps * REPLAY_ACTION_COMPONENT_COUNT, file) !=
                (size_t)exported_steps * REPLAY_ACTION_COMPONENT_COUNT ||
            fwrite(&(int){2}, sizeof(int), 1, file) != 1) {
            fprintf(stderr, "failed to write compressed replay file\n");
            fclose(file);
            free(compressed);
            free(reward_compressed);
            return;
        }
        fclose(file);
    }
    free(compressed);
    free(reward_compressed);
};

static void saveReplayToFile(Drive* env) {
    char file_name[256];
    sprintf(file_name, "%s/%s", env->replay_dir, "replay.bin");

    FILE* file = fopen(file_name, "wb");
    if (file == NULL) {
        fprintf(stderr, "failed to open replay file for writing\n");
        return;
    }

    fwrite(&env->export_log.num_actors, sizeof(int), 1, file);
    int road_records = env->num_roads + env->num_eval_traffic_light_lines;
    fwrite(&road_records, sizeof(int), 1, file);

    int exported_steps = fmin(env->timestep+1, env->export_log.capacity);

    for (int i = 0; i < env->export_log.num_actors; i++) {
        Entity* e = &env->entities[env->export_log.actor_indices[i]];
        fwrite(&e->type, sizeof(int), 1, file);

        if (e->type == VEHICLE || e->type == PEDESTRIAN || e->type == CYCLIST) {
            fwrite(&exported_steps, sizeof(int), 1, file);
            fwrite(env->export_log.traj_x + i * env->export_log.capacity, sizeof(float), exported_steps, file);
            fwrite(env->export_log.traj_y + i * env->export_log.capacity, sizeof(float), exported_steps, file);
            fwrite(env->export_log.traj_z + i * env->export_log.capacity, sizeof(float), exported_steps, file);
            fwrite(env->export_log.traj_vx + i * env->export_log.capacity, sizeof(float), exported_steps, file);
            fwrite(env->export_log.traj_vy + i * env->export_log.capacity, sizeof(float), exported_steps, file);
            fwrite(env->export_log.traj_vz + i * env->export_log.capacity, sizeof(float), exported_steps, file);
            fwrite(env->export_log.heading + i * env->export_log.capacity, sizeof(float), exported_steps, file);
            fwrite(env->export_log.valid + i * env->export_log.capacity, sizeof(int), exported_steps, file);
        } else {
            fwrite(&e->array_size, sizeof(int), 1, file);
            fwrite(e->traj_x, sizeof(float), e->array_size, file);
            fwrite(e->traj_y, sizeof(float), e->array_size, file);
            fwrite(e->traj_z, sizeof(float), e->array_size, file);
        }

        fwrite(&e->width, sizeof(float), 1, file);
        fwrite(&e->length, sizeof(float), 1, file);
        fwrite(&e->height, sizeof(float), 1, file);

        if (e->multi_goal_count) {
            fwrite(e->multi_goal_position_x, sizeof(float), 1, file);
            fwrite(e->multi_goal_position_y, sizeof(float), 1, file);
            fwrite(e->multi_goal_position_z, sizeof(float), 1, file);
        } else {
            fwrite(&e->goal_position_x, sizeof(float), 1, file);
            fwrite(&e->goal_position_y, sizeof(float), 1, file);
            fwrite(&e->goal_position_z, sizeof(float), 1, file);
        }

        int mark_as_expert = 1;
        fwrite(&mark_as_expert, sizeof(int), 1, file);
    }

    for (int i = 0; i < env->num_roads; i++) {
        const StaticRoadEntity* road = &env->static_road_entities[i];
        int raw_type = road->type;
        if (road->type == ROAD_LANE && road->turns_left) raw_type |= MAP_LANE_LEFT_TURN_FLAG;
        const int* light_states = road->traffic_light_idx >= 0
            ? env->export_log.traffic_light_states + (size_t)road->traffic_light_idx * env->export_log.capacity : NULL;
        if (light_states) raw_type |= MAP_TRAFFIC_LIGHT_SEQUENCE_FLAG;
        if (road->type == TRAFFIC_LIGHT_STOP_LINE && road->traffic_light_off_type == STOP_SIGN)
            raw_type |= MAP_TRAFFIC_LIGHT_YIELD_FLAG;
        fwrite(&raw_type, sizeof(int), 1, file);
        fwrite(&road->array_size, sizeof(int), 1, file);
        fwrite(road->traj_x, sizeof(float), road->array_size, file);
        fwrite(road->traj_y, sizeof(float), road->array_size, file);
        fwrite(road->traj_z, sizeof(float), road->array_size, file);
        // Road dimensions and goal are unused. Signals carry their source ID.
        float unused[6] = {0};
        fwrite(unused, sizeof(float), 6, file);
        int osm_id = road->type == CROSSWALK ? road->crosswalk_id : road->stop_line_id;
        fwrite(&osm_id, sizeof(int), 1, file);
        if (light_states) {
            // Reuse the map sequence field for actual colors at each recorded frame.
            fwrite(&exported_steps, sizeof(int), 1, file);
            fwrite(light_states, sizeof(int), exported_steps, file);
        }
    }
    for (int i = 0; i < env->num_eval_traffic_light_lines; i++) {
        const EvalTrafficLightLine* line = &env->eval_traffic_light_lines[i];
        int header[] = {EVAL_TRAFFIC_LIGHT_LINE, 2};
        float zeros[8] = {0}; // Z coordinates, dimensions and goal.
        fwrite(header, sizeof(int), 2, file);
        fwrite(line->x, sizeof(float), 2, file);
        fwrite(line->y, sizeof(float), 2, file);
        fwrite(zeros, sizeof(float), 8, file);
        fwrite(&line->traffic_light_idx, sizeof(int), 1, file);
    }
    fclose(file);

    saveAgentObservationsReplayToFile(env);
}

void c_close(Drive* env){
    if (env->observation_neighborhoods) {
        for (int i = 0; i < env->active_agent_count; i++) {
            free(env->observation_neighborhoods[i].metrics.segments);
            free(env->observation_neighborhoods[i].segments);
        }
        free(env->observation_neighborhoods);
    }
    free_priority_tracker(env);
    for (int i = 0; i < env->num_exit_orders; i++) {
        free(env->exit_orders[i].traj_x);
        free(env->exit_orders[i].traj_y);
    }
    free(env->exit_orders);
    free(env->eval_traffic_light_lines);
    for(int i = 0; i < env->num_objects; i++){
        free_entity(&env->entities[i]);
    }
    free(env->entities);
    free(env->active_agent_indices);
    free(env->logs);
    free(env->collision_counts);
    free(env->expert_collision_counts);
    free(env->offroad_counts);
    free(env->stop_line_counts);
    free(env->comfort_violation_counts);
    free(env->lane_center_offset_counts);
    free(env->acceleration_action_counts);
    free(env->steering_action_counts);
    free(env->speed_counts);
    if (env->static_road_map) {
        release_static_road_map(env->static_road_map);
    } else {
        // Also used for maps loaded only to count active agents, before init().
        free_static_road_entities(env->static_road_entities, env->num_roads);
        free_grid_map(env->grid_map);
        free(env->neighbor_offsets);
        freeTopologyGraph(env->topology_graph);
    }
    if (env->traffic_light_states) {
        for (int i = 0; i < env->num_traffic_lights; i++) free(env->traffic_light_states[i].sequence);
        free(env->traffic_light_states);
    }
    free(env->light_controllers);
    free(env->static_car_indices);
    free(env->expert_static_car_indices);
    // free(env->map_name);
    free(env->ini_file);
    free(env->export_log.traj_x);
    free(env->export_log.traj_y);
    free(env->export_log.traj_z);
    free(env->export_log.traj_vx);
    free(env->export_log.traj_vy);
    free(env->export_log.traj_vz);
    free(env->export_log.heading);
    free(env->export_log.actor_indices);
    free(env->export_log.valid);
    free(env->export_log.traffic_light_states);
    free(env->export_log.observations);
    free(env->export_log.reward_components);
    free(env->export_log.action_indices);
    free(env->replay_dir);
}

void allocate(Drive* env){
    init(env);
    int max_obs = drive_observation_size(env);
    env->observations = (float*)calloc(env->active_agent_count*max_obs, sizeof(float));
    env->actions = (float*)calloc(env->active_agent_count*2, sizeof(float));
    env->rewards = (float*)calloc(env->active_agent_count, sizeof(float));
    env->terminals= (unsigned char*)calloc(env->active_agent_count, sizeof(unsigned char));
    env->truncations = (unsigned char*)calloc(env->active_agent_count, sizeof(unsigned char));
}

void free_allocated(Drive* env){
    free(env->observations);
    free(env->actions);
    free(env->rewards);
    free(env->terminals);
    free(env->truncations);
    c_close(env);
}

float normalize_value(float value, float min, float max){
    return (value - min) / (max - min);
}

static inline float comfort_penalty_multiplier(float acceleration) {
    // Negative inputs represent braking, which only incurs a penalty below -3 m/s².
    if (acceleration < -3.0f || acceleration >= 1.5f) return 1.0f;
    return 0.0f;
}

// Continuous controls use the same offsets at the discrete command values.
static inline float interpolate_action_shift(float command, const float* values, const float* shifts, int count) {
    if (command <= values[0]) return shifts[0];
    for (int i = 1; i < count; i++) {
        if (command < values[i]) {
            float t = (command - values[i - 1]) / (values[i] - values[i - 1]);
            return shifts[i - 1] + t * (shifts[i] - shifts[i - 1]);
        }
    }
    return shifts[count - 1];
}

static inline float noisy_acceleration(const Entity* agent, float acceleration) {
    if (agent->max_control_noise == 0.0f) return acceleration;
    float noise = uniform_noise(agent->max_control_noise);
    return acceleration == 0.0f ? noise : acceleration * (1.0f + noise);
}

static inline float classic_steering_rate_limit(const Entity* agent, float target) {
    if (agent->low_steering_rate <= 0.0f || agent->high_steering_rate <= 0.0f) return 0.33f;
    float error = fabsf(target - agent->steering_angle);
    float span = agent->high_steering_rate_error - agent->low_steering_rate_error;
    float t = span > 0.0f ? clip((error - agent->low_steering_rate_error) / span, 0.0f, 1.0f) : 1.0f;
    // Convert nominal 10 Hz angle increments to rad/s, even for variable replay timesteps.
    return (agent->low_steering_rate + t * (agent->high_steering_rate - agent->low_steering_rate)) / 0.1f;
}

typedef struct {
    float value, rate;         // End of step.
    float change_rate, ramp;   // Signed command and duration before holding the rate.
} RateStep;

// For steering, integrate wheel rate to angle. For speed, integrate acceleration
// to velocity. Both change limits are positive magnitudes. Leave enough room
// to bring the rate to zero at the target using the opposite limit.
static inline RateStep integrate_limited_rate(float value, float rate, float target,
                                              float max_rate, float decrease, float increase, float dt) {
    if (dt <= 0.0f) return (RateStep){value, rate, 0.0f, 0.0f};
    const float stop_limit = rate > 0.0f ? decrease : increase;
    const float gap = target - value - rate * fabsf(rate) / (2.0f * stop_limit);
    const float distance = fabsf(gap);
    const float direction = copysignf(1.0f, gap);
    const float v = direction * rate;
    const float rise = direction < 0.0f ? decrease : increase;
    const float fall = direction < 0.0f ? increase : decrease;

    float desired = 0.0f;
    // Allow for roundoff when speed is reconstructed from the velocity components.
    float scale = fmaxf(1.0f, fmaxf(fabsf(value), fabsf(target)));
    bool on_braking_curve = distance <= 4.0f * FLT_EPSILON * scale;
    if (!on_braking_curve && v + rise * dt > 0.0f) {
        float safe_rate;
        if (v * dt > distance) {
            // Braking to w then coasting advances the stopping point by
            // w * (dt - (v-w)/fall). Solve for w at the target.
            float b = v - fall * dt;
            safe_rate = 0.5f * (b + sqrtf(b*b + 4.0f*fall*distance));
        } else if (rise == fall) {
            // Accelerating to w then coasting advances it by
            // w * (dt + v/a) - max(v,0)²/a, including a reversal through zero.
            safe_rate = (rise * distance + v * fmaxf(v, 0.0f)) / (rise * dt + v);
        } else {
            // Hard braking builds faster than it releases. Solve for w using
            // w*dt - (w-v)²/(2*rise) + w²/(2*fall) = remaining speed change.
            float b = rise * dt + v;
            float c = rise * direction * (target - value) + 0.5f * v * v;
            safe_rate = 2.0f * c / (b + sqrtf(b*b + 2.0f * (rise/fall - 1.0f) * c));
        }
        desired = direction * fminf(max_rate, safe_rate);
        float limit = desired < rate ? decrease : increase;
        on_braking_curve = safe_rate <= max_rate && fabsf(desired - rate) <= limit * dt;
    }

    // Choose one of -decrease, 0, +increase. Once the requested rate is reached, hold it
    // for the rest of this step. Integrate the ramp and the plateau exactly.
    float change = desired - rate;
    float a = change < 0.0f ? decrease : increase;
    float acceleration = change == 0.0f ? 0.0f : copysignf(a, change);
    float ramp = fminf(dt, fabsf(change) / a);
    float next = fabsf(change) <= a * dt ? desired : rate + acceleration * dt;
    if (on_braking_curve) {
        // Integrate backwards from rest at the target to avoid rounding past it.
        float release = next > 0.0f ? decrease : increase;
        value = target - next * fabsf(next) / (2.0f * release);
    } else {
        value += 0.5f * (rate + next) * ramp + next * (dt - ramp);
    }
    return (RateStep){value, next, acceleration, ramp};
}

static inline void step_steering(Entity* agent, float target, float max_rate, float dt) {
    const float limit = agent->steering_jerk > 0.0f ? agent->steering_jerk : DEFAULT_STEERING_JERK;
    if (agent->max_control_noise > 0.0f) max_rate *= 1.0f + uniform_noise(agent->max_control_noise);
    RateStep step = integrate_limited_rate(agent->steering_angle, agent->steering_rate, target, max_rate, limit, limit, dt);
    agent->steering_angle = step.value;
    agent->steering_rate = step.rate;
}

static inline float acceleration_limit(const Entity* agent) {
    return 9.81 * (agent->friction_coefficient == 0.0f ? 1.0f : agent->friction_coefficient);
}

static inline float integrate_acceleration_interval(Entity* agent, float speed, float command, bool reversing,
                                                   float decrease, float jerk, float dt, float* travel) {
    const float low = reversing ? -MAX_REVERSE_SPEED : 0.0f;
    const float high = reversing ? 0.0f : vehicle_max_speed(agent);
    // Follow the requested acceleration until it must taper off to respect the speed bounds.
    const float target = command < 0.0f ? low : high;
    RateStep step = integrate_limited_rate(clip(speed, low, high), agent->a_long, target, fabsf(command), decrease, jerk, dt);
    float next_speed = clip(step.value, low, high);
    // Integrate speed backwards from the endpoint, accounting for the linear acceleration ramp.
    float distance = next_speed * dt - 0.5f * step.rate * dt * dt
                   + (step.rate - agent->a_long) * step.ramp * step.ramp / 6.0f;
    *travel += clip(distance, low * dt, high * dt);
    agent->jerk_long = step.change_rate;
    agent->a_long = step.rate;
    return next_speed;
}

static inline float step_acceleration(Entity* agent, float speed, float command, bool reversing,
                                      bool hard_braking, float dt, float* travel) {
    const float jerk = agent->acceleration_jerk > 0.0f ? agent->acceleration_jerk : DEFAULT_ACCELERATION_JERK;
    const float decrease = hard_braking ? -HARD_BRAKE_JERK : jerk;
    const float limit = acceleration_limit(agent);
    const float request = clip(noisy_acceleration(agent, command), -limit, limit);

    // Only a new command to speed up can start an overshoot, including in reverse.
    // Noise, holding the command and returning from the peak must not restart it.
    if (command != agent->last_acceleration_command) {
        agent->last_acceleration_command = command;
        agent->acceleration_peak = 0.0f;
        const bool accelerating = reversing ? command < 0.0f && request < agent->a_long
                                            : command > 0.0f && request > agent->a_long;
        if (accelerating && agent->acceleration_overshoot > 0.0f) {
            const float ramp_jerk = reversing ? -decrease : jerk;
            agent->acceleration_peak = clip(request + ramp_jerk * agent->acceleration_overshoot, -limit, limit);
        }
    }

    *travel = 0.0f;
    float remaining = dt;
    float initial_jerk = 0.0f;
    // Release only to zero. A positive request then builds at the normal jerk,
    // even when both phases occur within the same simulation step.
    if (agent->a_long < 0.0f && command >= 0.0f) {
        const float release = agent->brake_release_jerk > 0.0f ? agent->brake_release_jerk : DEFAULT_BRAKE_RELEASE_JERK;
        const float time_to_zero = -agent->a_long / release;
        const float ramp = fminf(remaining, time_to_zero);
        speed = integrate_acceleration_interval(agent, speed, 0.0f, reversing, decrease, release, ramp, travel);
        if (time_to_zero <= remaining) agent->a_long = 0.0f;
        initial_jerk = agent->jerk_long;
        remaining -= ramp;
    }

    // Integrate up to the overshoot peak, then return to the requested acceleration.
    const float peak = agent->acceleration_peak;
    if (remaining > 0.0f && peak != 0.0f) {
        const float ramp_jerk = peak > 0.0f ? jerk : -decrease;
        const float time_to_peak = (peak - agent->a_long) / ramp_jerk;
        const float ramp = fminf(remaining, time_to_peak);
        speed = integrate_acceleration_interval(agent, speed, peak, reversing, decrease, jerk, ramp, travel);
        if (time_to_peak <= remaining || agent->a_long == peak || agent->jerk_long != ramp_jerk)
            agent->acceleration_peak = 0.0f;
        if (remaining == dt) initial_jerk = agent->jerk_long;
        remaining -= ramp;
    }
    if (remaining > 0.0f)
        speed = integrate_acceleration_interval(agent, speed, request, reversing, decrease, jerk, remaining, travel);
    if (remaining < dt) {
        agent->jerk_long = initial_jerk;
        *travel = clip(*travel, reversing ? -MAX_REVERSE_SPEED * dt : 0.0f,
                       reversing ? 0.0f : vehicle_max_speed(agent) * dt);
    }
    return speed;
}

static inline bool can_reverse(const Drive* env, const Entity* agent) {
    // Only classic discrete controls have the -5 command.
    return agent->reverse_enabled && agent->type == VEHICLE &&
        env->dynamics_model == CLASSIC && env->action_type != 1;
}

void move_dynamics(Drive* env, int action_idx, int agent_idx){
    Entity* agent = &env->entities[agent_idx];
    float action[2];
    if (env->action_type == 1) {
        const float (*issued)[2] = (const float(*)[2])env->actions;
        action[0] = issued[action_idx][0];
        action[1] = issued[action_idx][1];
    } else {
        const int (*issued)[2] = (const int(*)[2])env->actions;
        action[0] = issued[action_idx][0];
        action[1] = issued[action_idx][1];
        if (env->dynamics_model == CLASSIC) {
            // Logs/replays describe the issued policy action, as before. Only
            // the dynamics consume a delayed command; the input buffer is read-only.
            record_discrete_classic_action(env, action_idx, issued[action_idx][0], issued[action_idx][1]);
        }
    }
    // Preserve the selected command before delay, shifts, or actuator limits.
    // Continuous actions already use these normalized units.
    float longitudinal = action[0], lateral = action[1];
    const float acceleration_scale = ACCELERATION_VALUES[CLASSIC_ACCELERATION_ACTION_BINS - 1];
    const float steering_scale = STEERING_VALUES[CLASSIC_STEERING_ACTION_BINS - 1];
    const float speed_squared = agent->vx * agent->vx + agent->vy * agent->vy;
    const float speed = sqrtf(speed_squared);
    int changed_actions = 0;
    float action_penalty = 0.0f;
    if (env->dynamics_model == CLASSIC) {
        int previous = (agent->ego_history_head + EGO_HISTORY_CAPACITY - 1) % EGO_HISTORY_CAPACITY;
        const float* sample = agent->ego_history[previous];
        if (env->action_type != 1) {
            longitudinal = ACCELERATION_VALUES[(int)action[0]] / acceleration_scale;
            lateral = STEERING_VALUES[(int)action[1]] / steering_scale;
        }
        // Convert history deltas back to m/s² and radians, then divide by the full spans.
        // Below 1 km/h at the start of the step, only steering changes count.
        float delta_acceleration = speed < 1.0f / 3.6f ? 0.0f : fabsf(longitudinal - sample[5]) * acceleration_scale;
        float delta_steering = fabsf(lateral - sample[6]) * steering_scale;
        changed_actions = (delta_acceleration > 0.0f) + (delta_steering > 0.0f);
        action_penalty = 0.2f * (delta_acceleration / (acceleration_scale - ACCELERATION_VALUES[0])
            + delta_steering / (steering_scale - STEERING_VALUES[0]));
    } else if (env->action_type != 1) {
        longitudinal = JERK_LONG[(int)action[0]];
        longitudinal /= longitudinal < 0 ? 15.0f : 4.0f;
        lateral = JERK_LAT[(int)action[1]] / 4.0f;
    }
    agent->prev_x = agent->x;
    agent->prev_y = agent->y;
    record_ego_history(agent, longitudinal, lateral);
    delay_agent_action(agent, action);

    if (env->dynamics_model == CLASSIC) {
        // Classic dynamics model
        float acceleration, acceleration_shift, steering;

        if (env->action_type == 1) { // continuous
            acceleration = action[0] * acceleration_scale;
            steering = action[1] * steering_scale;
            acceleration_shift = interpolate_action_shift(acceleration, ACCELERATION_VALUES,
                agent->acceleration_shifts, CLASSIC_ACCELERATION_ACTION_BINS);
            steering += interpolate_action_shift(steering, STEERING_VALUES,
                agent->steering_shifts, CLASSIC_STEERING_ACTION_BINS);
        } else { // discrete
            int acceleration_index = (int)action[0];
            int steering_index = (int)action[1];
            acceleration = ACCELERATION_VALUES[acceleration_index];
            acceleration_shift = agent->acceleration_shifts[acceleration_index];
            steering = STEERING_VALUES[steering_index] + agent->steering_shifts[steering_index];
        }
        // Check the delayed command before its shift and friction. Braking to a stop
        // still counts as hard braking while moving.
        bool hard_braking = acceleration == ACCELERATION_VALUES[0];
        bool hard_braking_at_rest = speed_squared == 0.0f && hard_braking;
        if (!can_reverse(env, agent)) {
            agent->reverse_steps = 0;
        } else if (agent->reverse_steps < REVERSE_ENGAGE_STEPS) {
            agent->reverse_steps = hard_braking_at_rest ? agent->reverse_steps + 1 : 0;
        }
        bool reversing = agent->reverse_steps == REVERSE_ENGAGE_STEPS;
        if (reversing && acceleration < 0.0f) acceleration = -1.0f;
        else acceleration += acceleration_shift;
        float travel;
        float new_speed = step_acceleration(agent, reversing ? -speed : speed, acceleration,
                                            reversing, hard_braking, env->dt, &travel);
        acceleration = agent->a_long;
        if (reversing && new_speed == 0.0f) agent->reverse_steps = 0;
        env->logs[action_idx].avg_distance_driven_per_agent += fabsf(travel);

        step_steering(agent, steering, classic_steering_rate_limit(agent, steering), env->dt);
        // Apply the grip limit below only to the curvature used for motion.
        steering = agent->steering_angle;

        // Current state
        float x = agent->x;
        float y = agent->y;
        float heading = agent->heading;

        // Compute yaw rate
        float beta = tanh(.5*tanf(steering));

        float max_acceleration = acceleration_limit(agent);
        float max_lateral_acceleration = sqrtf(fmaxf(0.0f, max_acceleration*max_acceleration-acceleration*acceleration));
        float a_lat = new_speed * new_speed * cosf(beta)*tanf(steering) / agent->wheelbase;
        if (fabsf(a_lat) > max_lateral_acceleration) {
            steering = copysignf(atanf(max_lateral_acceleration / new_speed / new_speed * agent->wheelbase), steering);
            beta = tanh(.5*tanf(steering));
            a_lat = new_speed * new_speed * cosf(beta)*tanf(steering) / agent->wheelbase;
        }

        // The end speed sets velocity, while the integrated distance sets pose.
        float dir_x = cosf(heading + beta);
        float dir_y = sinf(heading + beta);
        x += travel * dir_x;
        y += travel * dir_y;
        heading += travel * cosf(beta) * tanf(steering) / agent->wheelbase;

        // Apply updates to the agent's state
        agent->x = x;
        agent->y = y;
        agent->heading = heading;
        agent->heading_x = cosf(heading);
        agent->heading_y = sinf(heading);
        agent->vx = new_speed * dir_x;
        agent->vy = new_speed * dir_y;

        float longitudinal_multiplier = (reversing || hard_braking_at_rest)
            ? 0.0f : comfort_penalty_multiplier(acceleration);
        float lateral_multiplier = comfort_penalty_multiplier(fabsf(a_lat));
        int comfort_violations = changed_actions + (longitudinal_multiplier > 0.0f) + (lateral_multiplier > 0.0f);
        if (comfort_violations > 0) {
            int comfort_bin = clipped_scaled_bin(agent->comfort_reward_coefficient, 10000.0f, COEFFICIENT_COUNT_BINS);
            env->comfort_violation_counts[comfort_bin] += comfort_violations;
        }

        float comfort_reward = -agent->comfort_reward_coefficient *
            (longitudinal_multiplier + lateral_multiplier + action_penalty);
        env->rewards[action_idx] += comfort_reward;
        record_reward_component(env, action_idx, REWARD_COMPONENT_COMFORT, comfort_reward);
    } else {
        // JERK dynamics model
        // Extract action components
        float a_long, a_lat;
        if (env->action_type == 1) { // continuous
            // Asymmetric scaling for longitudinal jerk to match discrete action space
            // Discrete: JERK_LONG = [-15, -4, 0, 4] (more braking than acceleration)
            float a_long_action = action[0];  // [-1, 1]
            if (a_long_action < 0) {
                a_long = a_long_action * (-JERK_LONG[0]);  // Negative: [-1, 0] → [-15, 0] (braking)
            } else {
                a_long = a_long_action * JERK_LONG[3];   // Positive: [0, 1] → [0, 4] (acceleration)
            }

            // Symmetric scaling for lateral jerk
            a_lat = action[1] * JERK_LAT[2];
        } else { // discrete
            int a_long_idx = (int)action[0];
            int a_lat_idx = (int)action[1];
            a_long = JERK_LONG[a_long_idx];
            a_lat = JERK_LAT[a_lat_idx];
        }

        // Calculate new acceleration
        float a_long_new = agent->a_long + a_long * env->dt;
        float a_lat_new = agent->a_lat + a_lat * env->dt;

        // Make it easy to stop with 0 accel
        if (agent->a_long * a_long_new < 0) {
            a_long_new = 0.0f;
        } else {
            a_long_new = clip(a_long_new, -5.0f, 2.5f);
        }

        if (agent->a_lat * a_lat_new < 0) {
            a_lat_new = 0.0f;
        } else {
            a_lat_new = clip(a_lat_new, -4.0f, 4.0f);
        }

        // Jerk actions have no -5 acceleration command to engage reverse.
        // Keep per-step noise out of the accumulated jerk state.
        float acceleration = noisy_acceleration(agent, 0.5f * (a_long_new + agent->a_long));
        float v_new = clip(speed + acceleration * env->dt, 0.0f, 20.0f);

        // Calculate new steering angle
        float signed_curvature = a_lat_new / fmaxf(v_new * v_new, 1e-5f);
        signed_curvature = copysignf(fmaxf(fabsf(signed_curvature), 1e-5f), signed_curvature);
        float steering_angle = atanf(signed_curvature * agent->wheelbase);
        step_steering(agent, clip(steering_angle, -0.55f, 0.55f), 0.6f, env->dt);

        // Update curvature and accel to account for limited steering
        signed_curvature = tanf(agent->steering_angle) / agent->wheelbase;
        a_lat_new = v_new * v_new * signed_curvature;

        // Calculate resulting movement using bicycle dynamics
        float d = 0.5f * (v_new + speed) * env->dt;
        float theta = d * signed_curvature;
        float dx_local, dy_local;

        if (fabsf(signed_curvature) < 1e-5f || fabsf(theta) < 1e-5f) {
            dx_local = d;
            dy_local = 0.0f;
        } else {
            dx_local = sinf(theta) / signed_curvature;
            dy_local = (1.0f - cosf(theta)) / signed_curvature;
        }

        float dx = dx_local * agent->heading_x - dy_local * agent->heading_y;
        float dy = dx_local * agent->heading_y + dy_local * agent->heading_x;

        // Update everything
        agent->x += dx;
        agent->y += dy;
        agent->jerk_long = (a_long_new - agent->a_long) / env->dt;
        agent->jerk_lat = (a_lat_new - agent->a_lat) / env->dt;
        agent->a_long = a_long_new;
        agent->a_lat = a_lat_new;
        agent->heading = normalize_heading(agent->heading + theta);
        agent->heading_x = cosf(agent->heading);
        agent->heading_y = sinf(agent->heading);
        agent->vx = v_new * agent->heading_x;
        agent->vy = v_new * agent->heading_y;
    }

    return;
}

// A separate actor index is rebuilt from current positions for each observation
// update. Road geometry stays in the shared, immutable GridMap.
#define ACTOR_OBSERVATION_CELL_SIZE 50.0f
#define ACTOR_OBSERVATION_BUCKETS 16384  // Power of two; hash collisions are harmless.
#define ACTOR_OBSERVATION_WORDS ((MAX_AGENTS + 63) / 64)

typedef struct {
    float x, y, heading_x, heading_y, width, length, speed, travel_speed;
    int type;
} ObservedActor;

// Zero-initialize before the first build; release the cache after the last use.
struct ActorObservationGrid {
    int heads[ACTOR_OBSERVATION_BUCKETS];
    int next[MAX_AGENTS];
    int usable;
    ActorObservationPartners* partners;
    int partner_capacity;
    ObservedActor* actors;
};

// Entity also carries trajectories and a long history. Neighbors only need
// this compact snapshot, reused by observations and the safety broad phase.
static void prepare_observed_actors(const Drive* env, ActorObservationGrid* grid) {
    if (grid->actors || !env->num_objects)
        return;
    grid->actors = malloc((size_t)env->num_objects * sizeof(*grid->actors));
    if (!grid->actors)
        RAISE_MEMORY_ERROR();
    for (int i = 0; i < env->num_objects; i++) {
        const Entity* e = &env->entities[i];
        float speed = sqrtf(e->vx * e->vx + e->vy * e->vy);
        // Partners see the direction of travel. Keep the body pose for ego,
        // steering and collision geometry, even when backing through a turn.
        bool backwards = e->type == VEHICLE && speed > 0.0f && moving_backwards(e);
        grid->actors[i] = (ObservedActor){e->x,
                                          e->y,
                                          backwards ? e->vx / speed : e->heading_x,
                                          backwards ? e->vy / speed : e->heading_y,
                                          e->width,
                                          e->length,
                                          speed,
                                          e->type == VEHICLE ? trajectory_norm(e->vx, e->vy) : 0.0f,
                                          e->type};
    }
}

static inline float actor_detection_distance(const Entity* entity) {
    return entity->object_detection_distance > 0.0f ? entity->object_detection_distance : 50.0f;
}

static inline int observation_actor_index(const Drive* env, int rank) {
    return rank < env->active_agent_count
        ? env->active_agent_indices[rank]
        : env->static_car_indices[rank - env->active_agent_count];
}

static int actor_observation_cell(float position, int* cell) {
    double value = floor((double)position / ACTOR_OBSERVATION_CELL_SIZE);
    // Fall back to the original scan if coordinates cannot be indexed safely.
    if (!isfinite(value) || value <= INT_MIN || value >= INT_MAX) return 0;
    *cell = (int)value;
    return 1;
}

static inline unsigned actor_observation_bucket(int x, int y) {
    return ((uint32_t)x * 73856093u ^ (uint32_t)y * 19349663u)
        & (ACTOR_OBSERVATION_BUCKETS - 1);
}

static void build_actor_observation_grid(const Drive* env, ActorObservationGrid* grid) {
    free(grid->actors);
    grid->actors = NULL;
    grid->usable = 0;
    if (grid->partner_capacity < env->active_agent_count) {
        ActorObservationPartners* partners = realloc(grid->partners,
            (size_t)env->active_agent_count * sizeof(ActorObservationPartners));
        if (!partners) {
            fprintf(stderr, "Failed to allocate actor observation cache\n");
            abort();
        }
        grid->partners = partners;
        grid->partner_capacity = env->active_agent_count;
    }
    // The grid and cached partners describe the same snapshot of actor state.
    for (int i = 0; i < env->active_agent_count; i++) grid->partners[i].count = -1;
    // For small scenarios a direct scan costs less than constructing the grid.
    if (env->num_controllable_agents <= 128) return;
    assert(env->num_controllable_agents <= MAX_AGENTS);
    memset(grid->heads, -1, sizeof(grid->heads));
    for (int rank = 0; rank < env->num_controllable_agents; rank++) {
        const Entity* entity = &env->entities[observation_actor_index(env, rank)];
        int x, y;
        if (!actor_observation_cell(entity->x, &x) || !actor_observation_cell(entity->y, &y)) return;
        unsigned bucket = actor_observation_bucket(x, y);
        grid->next[rank] = grid->heads[bucket];
        grid->heads[bucket] = rank;
    }
    grid->usable = 1;
}

static void free_actor_observation_grid(ActorObservationGrid* grid) {
    free(grid->actors);
    grid->actors = NULL;
    free(grid->partners);
    grid->partners = NULL;
    grid->partner_capacity = 0;
    grid->usable = 0;
}

static int nearby_actor_indices(const Drive* env, const ActorObservationGrid* grid,
                                const Entity* ego, float radius, int* indices) {
    int count = 0;
    if (ego->respawn_timestep != -1) return 0;
    int min_x, max_x, min_y, max_y;
    if (!grid->usable ||
        !actor_observation_cell(ego->x - radius, &min_x) ||
        !actor_observation_cell(ego->x + radius, &max_x) ||
        !actor_observation_cell(ego->y - radius, &min_y) ||
        !actor_observation_cell(ego->y + radius, &max_y) ||
        // A full scan is cheaper for unusually large detection radii.
        ((double)max_x - min_x + 1) * ((double)max_y - min_y + 1) > env->num_controllable_agents) {
        for (int rank = 0; rank < env->num_controllable_agents; rank++)
            indices[count++] = observation_actor_index(env, rank);
        return count;
    }

    // Bits represent the original active-then-background order. This preserves
    // observation ordering and the 63-partner cutoff, and deduplicates buckets
    // when two neighboring cells hash to the same bucket.
    uint64_t candidates[ACTOR_OBSERVATION_WORDS] = {0};
    for (int y = min_y; y <= max_y; y++) {
        for (int x = min_x; x <= max_x; x++) {
            unsigned bucket = actor_observation_bucket(x, y);
            for (int rank = grid->heads[bucket]; rank != -1; rank = grid->next[rank])
                candidates[rank / 64] |= UINT64_C(1) << (rank % 64);
        }
    }
    int words = (env->num_controllable_agents + 63) / 64;
    for (int word = 0; word < words; word++) {
        uint64_t bits = candidates[word];
        while (bits) {
            int rank = word * 64 + __builtin_ctzll(bits);
            indices[count++] = observation_actor_index(env, rank);
            bits &= bits - 1;
        }
    }
    return count;
}

static int nearby_observation_actors(const Drive* env, const ActorObservationGrid* grid,
                                     const Entity* ego, int* indices) {
    return nearby_actor_indices(env, grid, ego, actor_detection_distance(ego), indices);
}

static int observation_actor_requires_visibility(Entity* ego, Entity* other) {
    float speed_squared = other->vx * other->vx + other->vy * other->vy;
    if (speed_squared < HIDDEN_VEHICLE_MIN_SPEED * HIDDEN_VEHICLE_MIN_SPEED) return 1;

    float dx = other->x - ego->x;
    float dy = other->y - ego->y;
    float length = hypotf(dx, dy) + 1e-6;
    dx /= length;
    dy /= length;

    float clearance_squared = vehicle_clearance_squared(ego, other);
    if (clearance_squared < HIDDEN_VEHICLE_FRONT_DISTANCE * HIDDEN_VEHICLE_FRONT_DISTANCE) {
        float heading_dot = ego->heading_x * other->heading_x + ego->heading_y * other->heading_y;
        float forward_dot = dx * ego->heading_x + dy * ego->heading_y;
        if (heading_dot >= HIDDEN_VEHICLE_FRONT_COS && forward_dot >= HIDDEN_VEHICLE_FRONT_COS) return 1;
    }

    return clearance_squared < HIDDEN_VEHICLE_REVEAL_DISTANCE * HIDDEN_VEHICLE_REVEAL_DISTANCE;
}

// Expiry follows simulation time even when an actor leaves the observation list.
// Observation refreshes within the same timestep must not resample hiding.
static int update_hidden_vehicles(Drive* env, Entity* ego) {
    if (!(ego->hide_other_vehicles_fraction > 0.0f) || ego->respawn_timestep != -1) {
        reset_hidden_vehicles(ego);
        return 0;
    }
    for (int i = 0; i < MAX_HIDDEN_VEHICLES; i++) {
        HiddenVehicle* hidden = &ego->hidden_vehicles[i];
        if (hidden->until_timestep == 0) continue;
        Entity* other = &env->entities[hidden->entity_idx];
        if (hidden->until_timestep <= env->timestep || other->respawn_timestep != -1 ||
            observation_actor_requires_visibility(ego, other)) {
            hidden->until_timestep = 0;
        }
    }
    int sample_hiding = ego->hidden_vehicles_update_step != env->timestep + 1;
    ego->hidden_vehicles_update_step = env->timestep + 1;
    return sample_hiding;
}

static void sample_hidden_actor(Drive* env, Entity* ego, int other_idx) {
    int free_slot = -1;
    for (int i = 0; i < MAX_HIDDEN_VEHICLES; i++) {
        const HiddenVehicle* hidden = &ego->hidden_vehicles[i];
        if (hidden->until_timestep == 0) {
            if (free_slot == -1) free_slot = i;
        } else if (hidden->entity_idx == other_idx) {
            return;
        }
    }
    if (free_slot == -1) return;
    // Each sampled miss persists for 30 steps, so scale its probability.
    double probability = ego->hide_other_vehicles_fraction / HIDDEN_VEHICLE_STEPS;
    if (rand() / ((double)RAND_MAX + 1.0) >= probability) return;
    Entity* other = &env->entities[other_idx];
    if (observation_actor_requires_visibility(ego, other)) return;
    ego->hidden_vehicles[free_slot].entity_idx = other_idx;
    ego->hidden_vehicles[free_slot].until_timestep = env->timestep + HIDDEN_VEHICLE_STEPS;
}

// Cache the first 63 candidates and sample hiding once for this frame.
// Observation writing and reward checks consult the same hidden slots.
static const ActorObservationPartners* visible_observation_actors(
        Drive* env, ActorObservationGrid* grid, int agent_slot) {
    ActorObservationPartners* partners = &grid->partners[agent_slot];
    if (partners->count >= 0) return partners;
    partners->count = 0;
    int agent_idx = env->active_agent_indices[agent_slot];
    Entity* ego = &env->entities[agent_idx];
    float radius = actor_detection_distance(ego);
    float max_distance = radius * radius;
    int nearby_actors[MAX_AGENTS];
    int nearby_count = nearby_observation_actors(env, grid, ego, nearby_actors);
    for (int j = 0; j < nearby_count && partners->count < MAX_VISIBLE_AGENTS - 1; j++) {
        int index = nearby_actors[j];
        const Entity* other = &env->entities[index];
        if (other->type > 3) break;
        if (index == agent_idx || other->respawn_timestep != -1) continue;
        float dx = other->x - ego->x, dy = other->y - ego->y;
        if (dx * dx + dy * dy > max_distance) continue;
        partners->indices[partners->count++] = index;
    }
    if (update_hidden_vehicles(env, ego)) {
        for (int j = 0; j < partners->count; j++)
            sample_hidden_actor(env, ego, partners->indices[j]);
    }
    return partners;
}

static int observation_actor_is_hidden(const Entity* ego, int other_idx, int timestep) {
    for (int i = 0; i < MAX_HIDDEN_VEHICLES; i++) {
        const HiddenVehicle* hidden = &ego->hidden_vehicles[i];
        if (hidden->entity_idx == other_idx && hidden->until_timestep > timestep) return 1;
    }
    return 0;
}

void collision_check(Drive* env, int agent_idx, const ActorObservationPartners* partners) {
    Entity* ego = &env->entities[agent_idx];
    ego->collided_with_agent_idx = -1;
    if (ego->x == INVALID_POSITION || ego->respawn_timestep != -1) return;
    for (int j = 0; j < partners->count; j++) {
        int index = partners->indices[j];
        Entity* other = &env->entities[index];
        float dx = other->x - ego->x, dy = other->y - ego->y;
        if (dx*dx + dy*dy > 225.0f || observation_actor_is_hidden(ego, index, env->timestep)) continue;
        if (check_aabb_collision(ego, other)) {
            ego->collided_with_agent_idx = index;
            ego->collision_state = VEHICLE_COLLISION;
            return;
        }
    }
}

// Standalone metric queries use the same rules as reset and step.
void compute_agent_metrics(Drive* env, int agent_idx) {
    compute_road_metrics(env, agent_idx, -1);
    if (env->num_controllable_agents <= 1) return;
    for (int slot = 0; slot < env->active_agent_count; slot++) {
        if (env->active_agent_indices[slot] != agent_idx) continue;
        ActorObservationGrid grid = {0};
        build_actor_observation_grid(env, &grid);
        collision_check(env, agent_idx, visible_observation_actors(env, &grid, slot));
        free_actor_observation_grid(&grid);
        return;
    }
}

static void apply_safety_penalties(Drive* env, ActorObservationGrid* actor_grid) {
    prepare_observed_actors(env, actor_grid);
    // Predict each participating actor at most once for this state snapshot.
    TTCPose* trajectories = NULL;
    unsigned char* predicted = NULL;
    int point_count = ttc_prediction_steps(env, SAFETY_TIME_SECONDS) + 1;
    for (int agent_slot = 0; agent_slot < env->active_agent_count; agent_slot++) {
        int agent_idx = env->active_agent_indices[agent_slot];
        Entity* ego = &env->entities[agent_idx];
        if (ego->type > 3) break;
        float speed_squared = ego->vx * ego->vx + ego->vy * ego->vy;
        if (ego->type != VEHICLE || ego->x == INVALID_POSITION || ego->respawn_timestep != -1 ||
            ego->collision_state == VEHICLE_COLLISION || speed_squared <= SAFETY_MIN_SPEED * SAFETY_MIN_SPEED) continue;

        const ActorObservationPartners* partners = visible_observation_actors(env, actor_grid, agent_slot);
        if (!partners->count) continue;
        float speed = sqrtf(speed_squared);
        float ttc_violation = 0;
        int lateral_violation = 0;
        for (int j = 0; j < partners->count; j++) {
            int other_idx = partners->indices[j];
            if (observation_actor_is_hidden(ego, other_idx, env->timestep)) continue;
            const ObservedActor* actor = &actor_grid->actors[other_idx];
            Entity* other = &env->entities[other_idx];
            if (actor->type < VEHICLE || actor->x == INVALID_POSITION) continue;
            float dx = fabsf(actor->x - ego->x), dy = fabsf(actor->y - ego->y);
            // Conservative world-axis bounds avoid unnecessary detailed geometry.
            float extent = 0.5f * (ego->length + ego->width + actor->length + actor->width);
            if (!lateral_violation && dx < extent + SAFETY_CLEARANCE && dy < extent + SAFETY_CLEARANCE &&
                vehicle_clearance_squared(ego, other) < SAFETY_CLEARANCE * SAFETY_CLEARANCE) {
                lateral_violation = 1;
            }
            if (actor->type != VEHICLE)
                continue;
            float travel = SAFETY_TIME_SECONDS * (speed + actor->travel_speed);
            if (dx <= extent + travel && dy <= extent + travel && !vehicle_approaches_from_behind(ego, other)) {
                if (!trajectories) {
                    trajectories = malloc((size_t)env->num_objects * point_count * sizeof(TTCPose));
                    predicted = calloc(env->num_objects, sizeof(unsigned char));
                    if (!trajectories || !predicted)
                        RAISE_MEMORY_ERROR();
                }
                TTCPose* ego_path = trajectories + (size_t)agent_idx * point_count;
                if (!predicted[agent_idx]) {
                    predict_vehicle_trajectory(env, ego, SAFETY_TIME_SECONDS, ego_path);
                    predicted[agent_idx] = 1;
                }
                TTCPose* other_path = trajectories + (size_t)other_idx * point_count;
                if (!predicted[other_idx]) {
                    predict_vehicle_trajectory(env, other, SAFETY_TIME_SECONDS, other_path);
                    predicted[other_idx] = 1;
                }
                float ttc = vehicle_time_to_collision(env, ego, ego_path, other, other_path,
                                                      SAFETY_TIME_SECONDS);
                if (ttc <= SAFETY_TIME_SECONDS) ttc_violation = fmaxf(ttc_violation, SAFETY_TIME_SECONDS - ttc);
            }
        }
        float reward = -(ttc_violation + lateral_violation) * SAFETY_COLLISION_FRACTION *
            ego->safety_reward_coefficient * (1.0f + 0.1f * sqrtf(speed_squared));
        env->rewards[agent_slot] += reward;
        record_reward_component(env, agent_slot, REWARD_COMPONENT_SAFETY, reward);
    }
    free(trajectories);
    free(predicted);
}

// Pure observation conversion: repeated calls never advance history.
static void write_ego_observation(const Drive* env, const Entity* e, float* obs) {
    const float c = e->heading_x, s = e->heading_y;
    // Safety penalties, comfort, then lane-following preferences.
    obs[0] = e->collision_reward_coefficient;
    obs[1] = e->safety_reward_coefficient;
    obs[2] = e->priority_violation_reward_coefficient;
    obs[3] = e->offroad_reward_coefficient;
    obs[4] = e->stop_line_reward_coefficient;
    obs[5] = e->comfort_reward_coefficient;
    obs[6] = e->lane_center_reward_coefficient;
    obs[7] = e->lane_align_reward_coefficient;
    obs[8] = e->speed_limit_coefficient;
    obs[9] = e->lane_center_bias;
    // Current speed, steering angle, maximum speed, reverse permission and dimensions.
    obs[10] = signed_speed(e) / MAX_SPEED;
    obs[11] = e->steering_angle / 0.667f;
    obs[12] = e->max_speed == 0.0f ? 1.0f : fminf(e->max_speed / MAX_SPEED, 1.0f);
    obs[EGO_REVERSE_ENABLED_IDX] = can_reverse(env, e);
    obs[14] = e->width / MAX_VEH_WIDTH;
    obs[15] = e->length / MAX_VEH_LEN;
    // Goal radius, arrival speed limit, geometry and remaining-goal flags.
    obs[16] = e->goal_radius / 3.0f;
    obs[EGO_GOAL_SPEED_IDX] = e->goal_speed / MAX_GOAL_SPEED;
    float* goals = obs + EGO_GOAL_START;
    float dx = e->goal_position_x - e->x, dy = e->goal_position_y - e->y;
    goals[0] = (dx * c + dy * s) * 0.005f;
    goals[1] = (-dx * s + dy * c) * 0.005f;
    // A stop looks like the route end until the vehicle completes it.
    int remaining = e->reached_final_goal ? 0 : e->multi_goal_count > 0
        ? e->multi_goal_count - e->multi_goal_idx : 1;
    bool show_next = remaining >= 2 && !e->intermediate_stop;
    if (show_next) {
        int next = e->multi_goal_idx + 1;
        dx = e->multi_goal_position_x[next] - e->x;
        dy = e->multi_goal_position_y[next] - e->y;
    }
    goals[2] = (dx * c + dy * s) * 0.005f;
    goals[3] = (-dx * s + dy * c) * 0.005f;
    goals[4] = show_next;
    goals[5] = remaining >= 1;
    // Current lane-relative pose.
    obs[EGO_LANE_START] = e->lane_heading_angle_diff;
    obs[EGO_LANE_START + 1] = e->metrics_array[LANE_LATERAL_OFFSET_IDX] > -100.0f
        ? e->metrics_array[LANE_LATERAL_OFFSET_IDX] / 4.0f : 0.0f;
    obs[EGO_LANE_START + 2] = (e->current_lane_idx >= 0 && e->current_lane_idx < env->num_roads
        ? road_speed_limit(&env->static_road_entities[e->current_lane_idx]) : DEFAULT_SPEED_LIMIT) / MAX_SPEED;
    // Ten past poses (XY and heading cos/sin), speeds and selected commands.
    float* history = obs + EGO_HISTORY_START;
    int index = e->ego_history_head;
    for (int k = 0; k < 10; k++) {
        if (index == 0) index = EGO_HISTORY_CAPACITY;
        index--;
        const float* h = e->ego_history[index];
        dx = h[0] - e->x;
        dy = h[1] - e->y;
        history[2*k] = (dx * c + dy * s) * 0.02f;
        history[2*k + 1] = (-dx * s + dy * c) * 0.02f;
        history[20 + 2*k] = h[2] * c + h[3] * s;
        history[20 + 2*k + 1] = h[3] * c - h[2] * s;
        history[40 + k] = h[4] / MAX_SPEED;
        history[55 + 2*k] = h[5];
        history[55 + 2*k + 1] = h[6];
    }
    // Speeds 20, 30, 40, 50 and 60 steps ago, adjacent to recent speeds.
    for (int k = 0; k < 5; k++) {
        int lag = 20 + 10*k;
        int index = (e->ego_history_head + EGO_HISTORY_CAPACITY - lag) % EGO_HISTORY_CAPACITY;
        history[50 + k] = e->ego_history[index][4] / MAX_SPEED;
    }
    if (env->dynamics_model == JERK) {
        obs[CLASSIC_EGO_FEATURES] = e->steering_angle / M_PI;
        obs[CLASSIC_EGO_FEATURES + 1] = e->a_long < 0 ? e->a_long / (-JERK_LONG[0]) : e->a_long / JERK_LONG[3];
        obs[CLASSIC_EGO_FEATURES + 2] = e->a_lat / JERK_LAT[2];
    }
}

// Keep the immutable geometry in observation order. Signal colors are per environment.
static void fill_road_observation_neighborhood(const Drive* env, int cell, RoadObservationNeighborhood* view) {
    const GridMap* grid = env->grid_map;
    int cx = cell % grid->grid_cols, cy = cell / grid->grid_cols;
    view->cell_key = cell + 1;
    view->count = view->has_signals = 0;
    if (grid->visible_offsets && grid->visible_offsets[cell] >= 0) {
        int begin = grid->visible_offsets[cell], end = grid->visible_offsets[cell + 1];
        if (end < 0)
            end = ~end;
        int count = end - begin;
        if (count > view->capacity) {
            int capacity = count <= INT_MAX - count / 4 ? count + count / 4 : count;
            RoadObservationSegment* segments = realloc(view->segments, (size_t)capacity * sizeof(*segments));
            if (!segments) {
                perror("road observation neighborhood");
                abort();
            }
            view->segments = segments;
            view->capacity = capacity;
        }
        for (int i = 0; i < count; i++) {
            RoadObservationSegment segment =
                grid->observation_segments[grid->observation_offsets[cell] + grid->visible_segments[begin + i]];
            view->segments[i] = segment;
            view->has_signals |= segment.type_feature == TRAFFIC_LIGHT_STOP_LINE - 4.0f;
        }
        view->count = count;
        return;
    }
    for (int j = 0; j < grid->vision_range * grid->vision_range; j++) {
        int x = cx + env->neighbor_offsets[2*j], y = cy + env->neighbor_offsets[2*j + 1];
        if ((unsigned)x >= (unsigned)grid->grid_cols || (unsigned)y >= (unsigned)grid->grid_rows) continue;
        int neighbor = y * grid->grid_cols + x;
        int begin = grid->observation_offsets[neighbor], end = grid->observation_offsets[neighbor + 1];
        for (int k = begin; k < end; k++) {
            if (view->count == view->capacity) {
                int capacity = view->capacity > INT_MAX / 2 ? INT_MAX : view->capacity ? 2 * view->capacity : 32;
                RoadObservationSegment* segments = realloc(view->segments, (size_t)capacity * sizeof(*segments));
                if (!segments) {
                    perror("road observation neighborhood");
                    abort();
                }
                view->segments = segments;
                view->capacity = capacity;
            }
            RoadObservationSegment segment = grid->observation_segments[k];
            view->segments[view->count++] = segment;
            view->has_signals |= segment.type_feature == TRAFFIC_LIGHT_STOP_LINE - 4.0f;
        }
    }
}

#if defined(__SSE2__) && (defined(__GNUC__) || defined(__clang__))
// Each packed record has the same channel order as the seven output floats.
// Adjacent stores overlap by one float. Mask the last store to the exact row width.
__attribute__((target("avx2"))) static void write_static_roads_avx2(const RoadObservationSegment* segments,
                                                                    int count, const Entity* ego, float* obs) {
    __m256 pos = _mm256_setr_ps(ego->x, ego->y, 0, 0, 0, 0, 0, 0);
    __m256 c = _mm256_set1_ps(ego->heading_x);
    __m256 s = _mm256_setr_ps(ego->heading_y, -ego->heading_y, 0, 0, ego->heading_y, -ego->heading_y, 0, 0);
    __m256 scale = _mm256_set1_ps(0.02f);
    for (int i = 0; i < count; i++) {
        __m256 v;
        memcpy(&v, &segments[i], sizeof(v));
        __m256 centered = _mm256_sub_ps(v, pos);
        __m256 other = _mm256_permute_ps(centered, _MM_SHUFFLE(2, 3, 0, 1));
        __m256 rot = _mm256_add_ps(_mm256_mul_ps(centered, c), _mm256_mul_ps(other, s));
        __m256 out = _mm256_blend_ps(v, rot, 0x30);
        out = _mm256_blend_ps(out, _mm256_mul_ps(rot, scale), 0x03);
        if (i + 1 < count)
            _mm256_storeu_ps(obs + 7 * i, out);
        else
            _mm256_maskstore_ps(obs + 7 * i, _mm256_setr_epi32(-1, -1, -1, -1, -1, -1, -1, 0), out);
    }
}
#endif

static inline void write_road_segment(const Entity* ego, const RoadObservationSegment* seg, float attribute,
                                      float type_feature, float* obs) {
    float c = ego->heading_x, s = ego->heading_y;
    float dx = seg->mid_x - ego->x, dy = seg->mid_y - ego->y;
    obs[0] = (dx * c + dy * s) * 0.02f;
    obs[1] = (-dx * s + dy * c) * 0.02f;
    obs[2] = seg->length;
    obs[3] = attribute;
    obs[4] = seg->dir_x * c + seg->dir_y * s;
    obs[5] = -seg->dir_x * s + seg->dir_y * c;
    obs[6] = type_feature;
}

static void write_static_roads(const RoadObservationSegment* segments, int count, const Entity* ego, float* obs) {
#if defined(__SSE2__) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx2")) {
        write_static_roads_avx2(segments, count, ego, obs);
        return;
    }
#endif
    for (int i = 0; i < count; i++)
        write_road_segment(ego, &segments[i], segments[i].attribute, segments[i].type_feature, obs + 7 * i);
}

// Only edges and lane centerlines have a radial cutoff. Evaluate it at the
// current pose, even when the cached cell has not changed since the last step.
static inline int road_segment_in_range(const RoadObservationSegment* seg, const Entity* ego) {
    float radius;
    if (seg->type_feature == ROAD_EDGE - 4.0f)
        radius = ego->road_edge_detection_distance;
    else if (seg->type_feature == ROAD_LANE - 4.0f)
        radius = ego->centerline_detection_distance;
    else
        return 1;
    if (radius <= 0.0f) return 1;
    float dx = seg->mid_x - ego->x, dy = seg->mid_y - ego->y;
    return dx * dx + dy * dy < radius * radius;
}

static inline bool drop_road_token(const RoadObservationSegment* seg, const Entity* ego, uint32_t* rng) {
    float rate = seg->type_feature == ROAD_LANE - 4.0f ? ego->dropout_lane :
                 seg->type_feature == ROAD_EDGE - 4.0f ? ego->dropout_boundary : 0.0f;
    if (rate <= 0.0f) return false;
    // Xorshift32 keeps the per-token draws local to this observation.
    *rng ^= *rng << 13;
    *rng ^= *rng >> 17;
    *rng ^= *rng << 5;
    return (*rng >> 8) < rate * (1u << 24);
}

// Record road-list positions [first, first + count) in an observation reference bitmask.
static inline void mark_road_positions(uint32_t* bits, int first, int count, int* overflow) {
    if (!bits) return;
    int last = first + count;
    if (last > OBS_REF_BITS) {
        *overflow = 1;
        last = OBS_REF_BITS;
    }
    for (int p = first; p < last; p++)
        bits[p >> 5] |= 1u << (p & 31);
}

// `bits` (optional) receives the positions in the cell's road list of every token written, in order.
static int write_road_observations_tracked(Drive* env, const Entity* ego, RoadObservationNeighborhood* view,
                                           float* obs, int* out_cell, uint32_t* bits, int* overflow) {
    int cell = getGridIndex(env, ego->x, ego->y);
    *out_cell = cell;
    if (cell < 0) return 0;
    if (view->cell_key != cell + 1)
        fill_road_observation_neighborhood(env, cell, view);
    bool dropout = ego->dropout_lane > 0 || ego->dropout_boundary > 0;
    if (!dropout && !view->has_signals &&
        ego->road_edge_detection_distance <= 0 && ego->centerline_detection_distance <= 0) {
        int count = view->count < MAX_ROAD_SEGMENT_OBSERVATIONS ? view->count : MAX_ROAD_SEGMENT_OBSERVATIONS;
        write_static_roads(view->segments, count, ego, obs);
        mark_road_positions(bits, 0, count, overflow);
        return count;
    }
    uint32_t rng = dropout ? (uint32_t)rand() + 1u : 0;
    // Count visible tokens before dropout so more distant roads cannot replace dropped ones.
    int visible = 0, written = 0;
    for (int i = 0; i < view->count && visible < MAX_ROAD_SEGMENT_OBSERVATIONS;) {
        int first = i;
        while (i < view->count && visible < MAX_ROAD_SEGMENT_OBSERVATIONS &&
               view->segments[i].type_feature != TRAFFIC_LIGHT_STOP_LINE - 4.0f &&
               road_segment_in_range(&view->segments[i], ego)) {
            visible++;
            if (drop_road_token(&view->segments[i], ego, &rng)) break;
            i++;
        }
        if (i != first) {
            write_static_roads(view->segments + first, i - first, ego, obs + 7 * written);
            mark_road_positions(bits, first, i - first, overflow);
            written += i - first;
        }
        if (i == view->count || visible == MAX_ROAD_SEGMENT_OBSERVATIONS) break;
        int position = i;
        const RoadObservationSegment* seg = &view->segments[i++];
        if (seg->type_feature != TRAFFIC_LIGHT_STOP_LINE - 4.0f) continue;
        const StaticRoadEntity* road = &env->static_road_entities[seg->road_idx];
        int color = road_traffic_light_color(env, road);
        if (color == TRAFFIC_LIGHT_OFF && road->traffic_light_off_type == NONE)
            continue;
        visible++;
        float feature = color == TRAFFIC_LIGHT_OFF ? road->traffic_light_off_type - 4.0f : seg->type_feature;
        float attribute = color == TRAFFIC_LIGHT_OFF ? seg->attribute : traffic_light_observation_value(color);
        write_road_segment(ego, seg, attribute, feature, obs + 7 * written++);
        mark_road_positions(bits, position, 1, overflow);
    }
    return written;
}

static inline int write_road_observations(Drive* env, const Entity* ego, RoadObservationNeighborhood* view,
                                          float* obs) {
    int cell, overflow = 0;
    return write_road_observations_tracked(env, ego, view, obs, &cell, NULL, &overflow);
}

static inline void perturb_partner_motion(float* x, float* y, float* speed) {
    *x += uniform_noise(0.03f);
    *y += uniform_noise(0.03f);
    float speed_error_limit = fminf(0.1f * *speed, 3.0f / 3.6f);
    *speed += uniform_noise(speed_error_limit);
}

#if defined(__SSE2__)
// A training batch is larger than the last-level cache. Build each row in
// L1, then stream whole cache lines to the externally owned output buffer.
static inline void stream_observation(float* dst, const float* src, int count) {
    while (((uintptr_t)dst & 63) && count) {
        *dst++ = *src++;
        count--;
    }
    while (count >= 16) {
        _mm_stream_ps(dst, _mm_loadu_ps(src));
        _mm_stream_ps(dst + 4, _mm_loadu_ps(src + 4));
        _mm_stream_ps(dst + 8, _mm_loadu_ps(src + 8));
        _mm_stream_ps(dst + 12, _mm_loadu_ps(src + 12));
        dst += 16;
        src += 16;
        count -= 16;
    }
    memcpy(dst, src, (size_t)count * sizeof(float));
}
#endif

void compute_observations(Drive* env, ActorObservationGrid* actor_grid) {
    // Refresh the snapshot even if observations are requested twice for the same grid.
    free(actor_grid->actors);
    actor_grid->actors = NULL;
    prepare_observed_actors(env, actor_grid);
    int ego_dim = drive_ego_features(env->dynamics_model);
    int max_obs = drive_observation_size(env);
    RoadObservationNeighborhood scratch = {0};
    float (*observations)[max_obs] = (float(*)[max_obs])env->observations;
    float row[max_obs];
    memset(row, 0, sizeof(row));
    if (env->tl_colors) {
        // The colors every traffic-light token below is written with.
        for (int l = 0; l < env->tl_color_count; l++) {
            int color = env->traffic_lights_enabled && env->traffic_light_states && l < env->num_traffic_lights
                ? env->traffic_light_states[l].traffic_light_color : TRAFFIC_LIGHT_OFF;
            env->tl_colors[l] = (int8_t)color;
        }
    }
    if (env->obs_refs) {
        // Rows that are not rewritten below describe an empty observation.
        memset(env->obs_refs, 0, (size_t)env->obs_ref_rows * OBS_REF_WORDS * sizeof(int32_t));
    }
    int previous_partners = 0, previous_roads = 0;
    for(int i = 0; i < env->active_agent_count; i++) {
        float* obs = row;
        Entity* ego_entity = &env->entities[env->active_agent_indices[i]];
        if (ego_entity->type > 3) {
            memset(observations[i], 0, (size_t)(env->active_agent_count - i) * max_obs * sizeof(float));
            if (env->obs_refs) {
                // An all-zero row: valid record with no cell, partners or roads.
                for (int k = i; k < env->active_agent_count && k < env->obs_ref_rows; k++) {
                    int32_t* ref = env->obs_refs + (size_t)k * OBS_REF_WORDS;
                    ref[OBS_REF_CELL] = -1;
                    ref[OBS_REF_INFO] = OBS_REF_VALID;
                }
            }
            break;
        }

        float cos_heading = ego_entity->heading_x;
        float sin_heading = ego_entity->heading_y;
        write_ego_observation(env, ego_entity, obs);

        // Relative Pos of other cars
        int obs_idx = ego_dim;
        int cars_seen = 0;
        const ActorObservationPartners* partners = visible_observation_actors(env, actor_grid, i);
        for(int j = 0; j < partners->count; j++) {
            if (observation_actor_is_hidden(ego_entity, partners->indices[j], env->timestep)) continue;
            const ObservedActor* other_entity = &actor_grid->actors[partners->indices[j]];
            // Store original relative positions
            float dx = other_entity->x - ego_entity->x;
            float dy = other_entity->y - ego_entity->y;
            // Rotate to ego vehicle's frame
            float rel_x = dx*cos_heading + dy*sin_heading;
            float rel_y = -dx*sin_heading + dy*cos_heading;
            // relative heading
            float rel_heading_x = other_entity->heading_x * ego_entity->heading_x +
                     other_entity->heading_y * ego_entity->heading_y;  // cos(a-b) = cos(a)cos(b) + sin(a)sin(b)
            float rel_heading_y = other_entity->heading_y * ego_entity->heading_x -
                                other_entity->heading_x * ego_entity->heading_y;  // sin(a-b) = sin(a)cos(b) - cos(a)sin(b)

            float other_speed = other_entity->speed;
            if (ego_entity->observation_errors_enabled) {
                perturb_partner_motion(&rel_x, &rel_y, &other_speed);
                float angle = uniform_noise(3.0f * (float)M_PI / 180.0f);
                float c = cosf(angle), s = sinf(angle);
                float x = rel_heading_x * c - rel_heading_y * s;
                rel_heading_y = rel_heading_x * s + rel_heading_y * c;
                rel_heading_x = x;
            }
            // Store observations with correct indexing
            obs[obs_idx] = rel_x * 0.02f;
            obs[obs_idx + 1] = rel_y * 0.02f;
            obs[obs_idx + 2] = other_entity->width / MAX_VEH_WIDTH;
            obs[obs_idx + 3] = other_entity->length / MAX_VEH_LEN;
            obs[obs_idx + 4] = rel_heading_x;
            obs[obs_idx + 5] = rel_heading_y;
            obs[obs_idx + 6] = other_speed / MAX_SPEED;
            cars_seen++;
            obs_idx += 7;  // Move to next observation slot
        }
        int remaining_partner_obs = (MAX_VISIBLE_AGENTS - 1 - cars_seen) * 7;
        if (previous_partners > cars_seen)
            memset(obs + obs_idx, 0, (size_t)(previous_partners - cars_seen) * 7 * sizeof(float));
        previous_partners = cars_seen;
        obs_idx += remaining_partner_obs;
        RoadObservationNeighborhood* view = env->observation_neighborhoods
            ? &env->observation_neighborhoods[i] : &scratch;
        int32_t* ref = env->obs_refs && i < env->obs_ref_rows ? env->obs_refs + (size_t)i * OBS_REF_WORDS : NULL;
        int cell = -1, overflow = 0;
        int written = write_road_observations_tracked(env, ego_entity, view, &obs[obs_idx], &cell,
                                                      ref ? (uint32_t*)(ref + OBS_REF_HEADER_WORDS) : NULL,
                                                      &overflow);
        if (ref) {
            memcpy(ref + OBS_REF_POSE, &ego_entity->x, sizeof(float));
            memcpy(ref + OBS_REF_POSE + 1, &ego_entity->y, sizeof(float));
            memcpy(ref + OBS_REF_POSE + 2, &ego_entity->heading_x, sizeof(float));
            memcpy(ref + OBS_REF_POSE + 3, &ego_entity->heading_y, sizeof(float));
            ref[OBS_REF_CELL] = cell;
            ref[OBS_REF_INFO] = cars_seen | written << 8 | (overflow ? OBS_REF_OVERFLOW : 0) | OBS_REF_VALID;
        }
        if (previous_roads > written)
            memset(obs + obs_idx + 7 * written, 0, (size_t)(previous_roads - written) * 7 * sizeof(float));
        previous_roads = written;
#if defined(__SSE2__)
        if (env->active_agent_count >= 512)
            stream_observation(observations[i], obs, max_obs);
        else
#endif
            memcpy(observations[i], obs, (size_t)max_obs * sizeof(float));

        if (env->export_replay_enabled && env->export_log.observations &&
            i < env->export_log.num_agents && env->timestep < env->export_log.capacity) {
            float (*export_obs)[env->export_log.capacity][max_obs] = (float (*)[env->export_log.capacity][max_obs]) env->export_log.observations;
            memcpy(&export_obs[i][env->timestep][0], obs, max_obs * sizeof(float));
        }
    }
#if defined(__SSE2__)
    if (env->active_agent_count >= 512)
        _mm_sfence();
#endif
    free(scratch.segments);
}

static int find_forward_projection_on_lane(const StaticRoadEntity* lane, Entity* agent, int* out_segment_idx, float* out_fraction) {
    int best_idx = -1;
    float best_dist_sq = 1e30f;

    for (int i = 1; i < lane->array_size; i++) {
        float x0 = lane->traj_x[i - 1];
        float y0 = lane->traj_y[i - 1];
        float x1 = lane->traj_x[i];
        float y1 = lane->traj_y[i];
        float dx = x1 - x0;
        float dy = y1 - y0;
        float seg_len_sq = dx * dx + dy * dy;
        if (seg_len_sq < 1e-6f) continue;

        float to_agent_x = agent->x - x0;
        float to_agent_y = agent->y - y0;
        float t = (to_agent_x * dx + to_agent_y * dy) / seg_len_sq;
        if (t < 0.0f) t = 0.0f;
        else if (t > 1.0f) t = 1.0f;

        float proj_x = x0 + t * dx;
        float proj_y = y0 + t * dy;

        float rel_x = proj_x - agent->x;
        float rel_y = proj_y - agent->y;
        float forward = rel_x * agent->heading_x + rel_y * agent->heading_y;
        if (forward < 0.0f) continue;

        float dist_sq = rel_x * rel_x + rel_y * rel_y;
        if (dist_sq < best_dist_sq) {
            best_dist_sq = dist_sq;
            best_idx = i;
            *out_fraction = t;
        }
    }

    if (best_idx != -1) {
        *out_segment_idx = best_idx;
        return 1;
    }

    return 0;
}

void compute_new_goal(Drive* env, int agent_idx) {
    Entity* agent = &env->entities[agent_idx];
    int current_lane = agent->current_lane_idx;

    if (current_lane < 0 || current_lane >= env->num_roads) return; // No current lane

    // Target distance: 40m ahead along the lane topology from agent's current position
    float target_distance = 40.0f;
    int current_entity = current_lane;
    const StaticRoadEntity* lane = &env->static_road_entities[current_entity];

    int initial_segment_idx = 1;
    float initial_fraction = 0.0f;
    if (!find_forward_projection_on_lane(lane, agent, &initial_segment_idx, &initial_fraction)) {
        int forward_idx = -1;
        for (int i = 0; i < lane->array_size; i++) {
            float to_point_x = lane->traj_x[i] - agent->x;
            float to_point_y = lane->traj_y[i] - agent->y;
            float dot = to_point_x * agent->heading_x + to_point_y * agent->heading_y;
            if (dot > 0.0f) {
                forward_idx = i;
                break;
            }
        }

        if (forward_idx == -1) {
            agent->goal_position_x = lane->traj_x[lane->array_size - 1];
            agent->goal_position_y = lane->traj_y[lane->array_size - 1];
            agent->sampled_new_goal = 0;
            return;
        }

        initial_segment_idx = forward_idx;
        if (initial_segment_idx == 0) initial_segment_idx = 1;
        initial_fraction = 0.0f;
    }

    float remaining_distance = target_distance;
    int first_lane = 1;

    // Traverse the topology graph starting from the vehicle's position forward
    while (current_entity != -1) {
        lane = &env->static_road_entities[current_entity];

        int start_idx = first_lane ? initial_segment_idx : 1;
        // Ensure start_idx is at least 1 to avoid accessing traj_x[i-1] with i=0
        if (start_idx < 1) start_idx = 1;
        first_lane = 0;

        for (int i = start_idx; i < lane->array_size; i++) {
            float prev_x = lane->traj_x[i - 1];
            float prev_y = lane->traj_y[i - 1];
            float next_x = lane->traj_x[i];
            float next_y = lane->traj_y[i];
            float seg_dx = next_x - prev_x;
            float seg_dy = next_y - prev_y;
            float segment_length = relative_distance_2d(prev_x, prev_y, next_x, next_y);

            if (remaining_distance <= segment_length) {
                agent->goal_position_x = next_x;
                agent->goal_position_y = next_y;
                agent->sampled_new_goal = 0;
                return;
            }

            remaining_distance -= segment_length;
        }

        int connected_lanes[5];
        int num_connected = getNextLanes(env->topology_graph, current_entity, connected_lanes, 5);

        if (num_connected == 0) {
            agent->goal_position_x = lane->traj_x[lane->array_size - 1];
            agent->goal_position_y = lane->traj_y[lane->array_size - 1];
            agent->sampled_new_goal = 0;
            return; // No further lanes to traverse
        }

        int random_idx = agent_idx % num_connected;
        current_entity = connected_lanes[random_idx];
    }
}

int short_term_goals() {
    return getenv("SHORT_TERM_GOALS") && strcmp(getenv("SHORT_TERM_GOALS"), "1") == 0;
}

int subsample_scenario() {
    return getenv("SUBSAMPLE_SCENARIO") && strcmp(getenv("SUBSAMPLE_SCENARIO"), "1") == 0;
}

static void set_route_goal(const Drive* env, Entity* e) {
    int idx = e->multi_goal_idx;
    e->goal_position_x = e->multi_goal_position_x[idx];
    e->goal_position_y = e->multi_goal_position_y[idx];
    e->goal_position_z = e->multi_goal_position_z[idx];
    // Sample once on activation so the goal stays consistent across observations.
    e->intermediate_stop = e->random_goal_stops_enabled && !env->use_goal_generation &&
        idx + 1 < e->multi_goal_count &&
        rand() / ((double)RAND_MAX + 1.0) < INTERMEDIATE_STOP_PROBABILITY;
}

void c_reset(Drive* env){
    memset(env->rewards, 0, env->active_agent_count * sizeof(float));
    memset(env->terminals, 0, env->active_agent_count * sizeof(unsigned char));
    memset(env->truncations, 0, env->active_agent_count * sizeof(unsigned char));

    if (env->export_replay_enabled && env->export_log.traj_x == NULL) {
        int export_all_agents = getenv("EXPORT_ALL_AGENTS") && strcmp(getenv("EXPORT_ALL_AGENTS"), "1") == 0;
        env->export_log.num_agents = (env->active_agent_count < 64 || export_all_agents)
            ? env->active_agent_count : 64;
        env->export_log.num_actors = env->export_log.num_agents + env->static_car_count;
        env->export_log.actor_indices = malloc((size_t)env->export_log.num_actors * sizeof(int));
        for (int i = 0; i < env->export_log.num_actors; i++)
            env->export_log.actor_indices[i] = i < env->export_log.num_agents
                ? env->active_agent_indices[i] : env->static_car_indices[i - env->export_log.num_agents];
        env->export_log.capacity = (env->scenario_length < MAX_EXPORT_STEPS - 2 || export_all_agents)
            ? env->scenario_length + 2 : MAX_EXPORT_STEPS;
        if (env->export_log.capacity < 1) env->export_log.capacity = 1;
        size_t actor_steps = (size_t)env->export_log.num_actors * env->export_log.capacity;
        env->export_log.traj_x = calloc(actor_steps, sizeof(float));
        env->export_log.traj_y = calloc(actor_steps, sizeof(float));
        env->export_log.traj_z = calloc(actor_steps, sizeof(float));
        env->export_log.traj_vx = calloc(actor_steps, sizeof(float));
        env->export_log.traj_vy = calloc(actor_steps, sizeof(float));
        env->export_log.traj_vz = calloc(actor_steps, sizeof(float));
        env->export_log.heading = calloc(actor_steps, sizeof(float));
        env->export_log.valid = calloc(actor_steps, sizeof(int));
        env->export_log.traffic_light_states =
            calloc((size_t)env->num_traffic_lights * env->export_log.capacity, sizeof(int));

        size_t agent_steps = (size_t)env->export_log.num_agents * env->export_log.capacity;
        int max_obs = drive_observation_size(env);
        env->export_log.observations = calloc(agent_steps * max_obs, sizeof(float));
        env->export_log.reward_components =
            calloc(agent_steps * REPLAY_REWARD_COMPONENT_COUNT, sizeof(float));
        env->export_log.action_indices =
            malloc(agent_steps * REPLAY_ACTION_COMPONENT_COUNT * sizeof(int));
    }
    if (env->export_replay_enabled && env->export_log.valid)
        memset(env->export_log.valid, 0, (size_t)env->export_log.num_actors * env->export_log.capacity * sizeof(int));
    if (env->export_replay_enabled && env->export_log.traffic_light_states)
        memset(env->export_log.traffic_light_states, 0, (size_t)env->num_traffic_lights * env->export_log.capacity * sizeof(int));
    if (env->export_replay_enabled && env->export_log.reward_components != NULL) {
        memset(
            env->export_log.reward_components,
            0,
            (size_t)env->export_log.num_agents * env->export_log.capacity * REPLAY_REWARD_COMPONENT_COUNT * sizeof(float));
    }
    if (env->export_replay_enabled && env->export_log.action_indices != NULL) {
        size_t action_count = (size_t)env->export_log.num_agents * env->export_log.capacity * REPLAY_ACTION_COMPONENT_COUNT;
        for (size_t i = 0; i < action_count; i++) {
            env->export_log.action_indices[i] = -1;
        }
    }
    bool subsample = subsample_scenario();
    bool trajectory_goal = short_term_goals() || subsample;
    if (subsample && env->scenario_length > 91) {
        env->init_steps = time(NULL) % (env->scenario_length - 91);
    }
    env->timestep = env->init_steps;
    set_start_position(env);
    init_traffic_lights(env);
    record_replay_trajectories(env);
    for(int x = 0;x<env->active_agent_count; x++){
        env->logs[x] = (Log){0};
        int agent_idx = env->active_agent_indices[x];
        env->entities[agent_idx].respawn_timestep = -1;
        env->entities[agent_idx].respawn_count = 0;
        env->entities[agent_idx].collided_before_goal = 0;
        env->entities[agent_idx].reached_goal_this_episode = 0;
        env->entities[agent_idx].reached_final_goal = 0;
        env->entities[agent_idx].sampled_new_goal = 0;
        env->entities[agent_idx].multi_goal_idx = 0;
        env->entities[agent_idx].intermediate_stop = 0;
        env->entities[agent_idx].metrics_array[COLLISION_IDX] = 0.0f;
        env->entities[agent_idx].metrics_array[OFFROAD_IDX] = 0.0f;
        env->entities[agent_idx].metrics_array[REACHED_GOAL_IDX] = 0.0f;
        env->entities[agent_idx].metrics_array[LANE_ALIGNED_IDX] = 0.0f;
        env->entities[agent_idx].metrics_array[AVG_DISPLACEMENT_ERROR_IDX] = 0.0f;
        env->entities[agent_idx].cumulative_displacement = 0.0f;
        env->entities[agent_idx].displacement_sample_count = 0;

        Entity* e = &env->entities[agent_idx];
        if (trajectory_goal) {
            e->goal_timestep = fmin(env->timestep + 90, e->array_size - 1);
            e->goal_position_x = e->traj_x[e->goal_timestep];
            e->goal_position_y = e->traj_y[e->goal_timestep];
        } else if (env->use_goal_generation) {
            e->goal_position_x = e->init_goal_x;
            e->goal_position_y = e->init_goal_y;
        } else if (e->multi_goal_count > 0) {
            set_route_goal(env, e);
        }

        compute_road_metrics(env, agent_idx, x);
    }

    ActorObservationGrid actor_grid = {0};
    build_actor_observation_grid(env, &actor_grid);
    for (int i = 0; i < env->active_agent_count; i++)
        collision_check(env, env->active_agent_indices[i], visible_observation_actors(env, &actor_grid, i));
    update_priority_tracker(env, 1, &actor_grid);
    compute_observations(env, &actor_grid);
    free_actor_observation_grid(&actor_grid);
}

void respawn_agent(Drive* env, int agent_idx){
    env->entities[agent_idx].x = env->entities[agent_idx].traj_x[0];
    env->entities[agent_idx].y = env->entities[agent_idx].traj_y[0];
    env->entities[agent_idx].prev_x = env->entities[agent_idx].x;
    env->entities[agent_idx].prev_y = env->entities[agent_idx].y;
    env->entities[agent_idx].heading = env->entities[agent_idx].traj_heading[0];
    env->entities[agent_idx].heading_x = cosf(env->entities[agent_idx].heading);
    env->entities[agent_idx].heading_y = sinf(env->entities[agent_idx].heading);
    env->entities[agent_idx].vx = env->entities[agent_idx].traj_vx[0];
    env->entities[agent_idx].vy = env->entities[agent_idx].traj_vy[0];
    env->entities[agent_idx].metrics_array[COLLISION_IDX] = 0.0f;
    env->entities[agent_idx].metrics_array[OFFROAD_IDX] = 0.0f;
    env->entities[agent_idx].metrics_array[REACHED_GOAL_IDX] = 0.0f;
    env->entities[agent_idx].metrics_array[LANE_ALIGNED_IDX] = 0.0f;
    env->entities[agent_idx].metrics_array[AVG_DISPLACEMENT_ERROR_IDX] = 0.0f;
    env->entities[agent_idx].cumulative_displacement = 0.0f;
    env->entities[agent_idx].displacement_sample_count = 0;
    env->entities[agent_idx].respawn_timestep = env->timestep;
    env->entities[agent_idx].current_lane_idx = -1;
    reset_dynamics(&env->entities[agent_idx]);
    env->entities[agent_idx].multi_goal_idx = 0;
    clear_action_queue(env, &env->entities[agent_idx]);
    reset_ego_history(&env->entities[agent_idx]);
    reset_hidden_vehicles(&env->entities[agent_idx]);
}

static bool is_final_goal(const Entity* e, bool short_term) {
    return short_term ? e->goal_timestep >= e->array_size - 1
                      : e->multi_goal_idx >= e->multi_goal_count - 1;
}

static float distance_to_goal(const Entity* e, bool final_goal) {
    if (final_goal || e->intermediate_stop)
        return relative_distance_2d(e->x, e->y, e->goal_position_x, e->goal_position_y);

    // Large vehicles can pass ordinary waypoints with any part of the body.
    float cos_heading = e->heading_x;
    float sin_heading = e->heading_y;

    float goal_x = e->goal_position_x - e->x;
    float goal_y = e->goal_position_y - e->y;

    float rel_goal_x = goal_x*cos_heading + goal_y*sin_heading;
    float rel_goal_y = -goal_x*sin_heading + goal_y*cos_heading;

    float dx = fmaxf(fabsf(rel_goal_x) - 0.5f * e->length, 0.0f);
    float dy = fmaxf(fabsf(rel_goal_y) - 0.5f * e->width, 0.0f);
    return sqrtf(dx * dx + dy * dy);
}

float compute_distance_to_goal(Entity* e) {
    return distance_to_goal(e, is_final_goal(e, short_term_goals()));
}

static bool at_route_goal(const Entity* e, bool short_term, float speed) {
    if (e->reached_final_goal) return false;
    bool final_goal = is_final_goal(e, short_term);
    bool arrival_ok = final_goal
        ? e->current_lane_idx == -1 || e->metrics_array[LANE_ALIGNED_IDX]
        : !e->intermediate_stop || speed == 0.0f || speed < e->goal_speed;
    return arrival_ok && distance_to_goal(e, final_goal) < e->goal_radius;
}

void c_step(Drive* env){
    memset(env->rewards, 0, env->active_agent_count * sizeof(float));
    memset(env->terminals, 0, env->active_agent_count * sizeof(unsigned char));
    memset(env->truncations, 0, env->active_agent_count * sizeof(unsigned char));

    env->timestep++;

    if (env->timestep > env->scenario_length + 1 && env->play_exactly_once) return;

    if (env->timestep == env->scenario_length) {
        memset(env->truncations, 1, env->active_agent_count * sizeof(unsigned char));
    }

    if (env->timestep == env->scenario_length + 1 && !env->play_exactly_once) {
        c_reset(env);
        return;
    }

    update_traffic_lights(env);

    // Move statix experts
    for (int i = 0; i < env->expert_static_car_count; i++) {
        int expert_idx = env->expert_static_car_indices[i];
        move_expert(env, env->actions, expert_idx);
    }
    // Process actions for all active agents
    for(int i = 0; i < env->active_agent_count; i++){
        env->logs[i].score = 0.0f;
        env->logs[i].episode_length += 1;
        int agent_idx = env->active_agent_indices[i];
        move_dynamics(env, i, agent_idx);
        record_speed_count(env, &env->entities[agent_idx]);
    }
    if (env->num_eval_traffic_light_lines > 0 && env->timestep < env->scenario_length)
        update_eval_traffic_light_lines(env);
    // Road-edge corrections can move an actor. Finish every correction before
    // building the positions shared by collisions, observations and safety.
    unsigned char previous_collisions[MAX_AGENTS];
    for (int i = 0; i < env->active_agent_count; i++) {
        int agent_idx = env->active_agent_indices[i];
        previous_collisions[i] = env->entities[agent_idx].collision_state;
        compute_road_metrics(env, agent_idx, i);
    }
    ActorObservationGrid actor_grid = {0};
    build_actor_observation_grid(env, &actor_grid);
    bool short_term = short_term_goals();
    for(int i = 0; i < env->active_agent_count; i++){
        int agent_idx = env->active_agent_indices[i];
        Entity* e = &env->entities[agent_idx];
        int prev_collision_state = previous_collisions[i];
        collision_check(env, agent_idx, visible_observation_actors(env, &actor_grid, i));
        int collision_state = e->collision_state;

        if(collision_state > 0){
            if (collision_state == VEHICLE_COLLISION && prev_collision_state != VEHICLE_COLLISION) {
                float speed = sqrtf(e->vx*e->vx + e->vy*e->vy);
                float collision_reward = -e->collision_reward_coefficient * (1 + 0.1 * speed);
                env->rewards[i] = collision_reward;
                record_reward_component(env, i, REWARD_COMPONENT_COLLISION, collision_reward);
                env->logs[i].collision_rate = 1.0f;
                env->logs[i].avg_collisions_per_agent += 1.0f;
                
                // With high coefficient the episode will end and any future
                // reward will not be counted to make it harder for the agent
                // to reward hack.
                if (e->collision_reward_coefficient >= 0.5f) {
                    env->terminals[i] = 1;
                }

                Entity* collided_with = &env->entities[e->collided_with_agent_idx];
                if (collided_with->mark_as_expert) {
                    int coef_bin = clipped_scaled_bin(e->collision_reward_coefficient, 100.0f, COEFFICIENT_COUNT_BINS);
                    env->expert_collision_counts[coef_bin]++;
                } else {
                    float coef1 = fminf(e->collision_reward_coefficient, collided_with->collision_reward_coefficient);
                    float coef2 = fmaxf(e->collision_reward_coefficient, collided_with->collision_reward_coefficient);
                    int coef1_bin = clipped_scaled_bin(coef1, 100.0f, COLLISION_COUNT_BINS);
                    int coef2_bin = clipped_scaled_bin(coef2, 100.0f, COLLISION_COUNT_BINS);
                    int joint_bin_idx = coef1_bin * COLLISION_COUNT_BINS + coef2_bin - coef1_bin * (coef1_bin + 1) / 2;
                    env->collision_counts[joint_bin_idx]++;
                }
            } else if (collision_state == VEHICLE_COLLISION) {
                // Continuing contact costs 1% per step, without another collision event.
                float speed = sqrtf(e->vx*e->vx + e->vy*e->vy);
                float collision_reward = -0.01f * e->collision_reward_coefficient * (1 + 0.1f * speed);
                env->rewards[i] += collision_reward;
                record_reward_component(env, i, REWARD_COMPONENT_COLLISION, collision_reward);
            } else if (collision_state == OFFROAD && prev_collision_state != OFFROAD) {
                float speed = sqrtf(e->vx*e->vx + e->vy*e->vy);
                float offroad_reward = -e->offroad_reward_coefficient * (1 + 0.1 * speed);
                env->rewards[i] = offroad_reward;
                env->logs[i].offroad_rate = 1.0f;
                record_reward_component(env, i, REWARD_COMPONENT_OFFROAD, offroad_reward);
                env->logs[i].avg_offroad_per_agent += 1.0f;
                int offroad_bin = clipped_scaled_bin(e->offroad_reward_coefficient, 100.0f, COEFFICIENT_COUNT_BINS);
                env->offroad_counts[offroad_bin]++;
                if (e->offroad_reward_coefficient >= 0.5f) {
                    env->terminals[i] = 1;
                }
            } else if (collision_state == RED_TRAFFIC_LIGHT_CROSSED) {
                // Geometry already requires new overlap with a specific red line.
                float stop_line_reward = -e->stop_line_reward_coefficient;
                env->rewards[i] = stop_line_reward;
                env->logs[i].stop_line_rate = 1.0f;
                record_reward_component(env, i, REWARD_COMPONENT_STOP_LINE, stop_line_reward);
                env->logs[i].avg_stop_line_per_agent += 1.0f;
                int stop_line_bin = clipped_scaled_bin(e->stop_line_reward_coefficient, 100.0f, COEFFICIENT_COUNT_BINS);
                env->stop_line_counts[stop_line_bin]++;
            }
            if(!env->entities[agent_idx].reached_goal_this_episode){
                env->entities[agent_idx].collided_before_goal = 1;
            }
        }

        int lane_aligned = e->metrics_array[LANE_ALIGNED_IDX];
        float lateral_offset = e->metrics_array[LANE_LATERAL_OFFSET_IDX];
        float lane_heading_angle_diff = e->lane_heading_angle_diff;
        float speed = sqrtf(e->vx*e->vx + e->vy*e->vy);
        float lane_reward_speed_factor = fminf(1.0f, speed / (30.0f / 3.6f));

        env->logs[i].lane_alignment_rate += lane_aligned;

        if (e->reverse_steps == REVERSE_ENGAGE_STEPS) {
            env->rewards[i] += REVERSE_REWARD;
            record_reward_component(env, i, REWARD_COMPONENT_REVERSE, REVERSE_REWARD);
        }

        if (lateral_offset > -100.0f && lane_heading_angle_diff < M_PI/3.0f) {
            float lane_center_reward = e->lane_center_reward_coefficient * (-fabsf(e->lane_center_bias - lateral_offset) + 0.05f / expf(fabsf(lateral_offset - e->lane_center_bias) - 0.5f));
            if (lane_center_reward > 0.0f) lane_center_reward *= lane_reward_speed_factor;
            env->rewards[i] += lane_center_reward;
            record_reward_component(env, i, REWARD_COMPONENT_LANE_CENTER, lane_center_reward);
            if (e->lane_center_reward_coefficient > 0.0f) {
                record_lane_center_offset_count(env, lateral_offset, e->lane_center_bias);
            }
        }

        float speed_limit_reward = compute_speed_limit_reward(env, e, speed);
        env->rewards[i] += speed_limit_reward;
        record_reward_component(env, i, REWARD_COMPONENT_SPEED_LIMIT, speed_limit_reward);

        if (lateral_offset > -100.0f) {
            env->logs[i].lane_lateral_offset += fabsf(lateral_offset);
            env->logs[i].lane_heading_angle_diff += lane_heading_angle_diff;
            env->logs[i].close_to_lane += 1.0f;

            float lane_align_reward = e->lane_align_reward_coefficient * (fminf(cosf(lane_heading_angle_diff), 0.0f) + 0.0025f * (1 - lane_heading_angle_diff / M_PI * 2.0f));
            if (lane_align_reward > 0.0f) lane_align_reward *= lane_reward_speed_factor;
            env->rewards[i] += lane_align_reward;
            record_reward_component(env, i, REWARD_COMPONENT_LANE_ALIGNMENT, lane_align_reward);

            if (speed > 2.5f) {
                float velocity_reward = 2.5e-4f * fmax(cosf(lane_heading_angle_diff), 0.0f);
                env->rewards[i] += velocity_reward;
                record_reward_component(env, i, REWARD_COMPONENT_VELOCITY, velocity_reward);
            }
        }

        if (at_route_goal(e, short_term, speed)) {
            bool final_goal = is_final_goal(e, short_term);
            env->rewards[i] += GOAL_REWARD;
            record_reward_component(env, i, REWARD_COMPONENT_GOAL, GOAL_REWARD);
            env->logs[i].num_goals_reached += 1;
            e->reached_goal_this_episode = 1;
            e->metrics_array[REACHED_GOAL_IDX] = 1.0f;
            e->reached_final_goal = final_goal;

            if (short_term) {
                if (!final_goal) {
                    int t = fmin(e->goal_timestep + 80, e->array_size - 1);
                    e->goal_timestep = t;
                    e->goal_position_x = e->traj_x[t];
                    e->goal_position_y = e->traj_y[t];
                }
            } else {
                e->sampled_new_goal = 1;
                if (e->multi_goal_count > 0) {
                    ++e->multi_goal_idx;
                    if (!final_goal) set_route_goal(env, e);
                } else {
                    env->terminals[i] = 1;
                }
            }
        }

        if (env->use_goal_generation && env->entities[agent_idx].sampled_new_goal) {
            compute_new_goal(env, agent_idx);
        }

        // Apply ADE reward
        float current_ade = env->entities[agent_idx].metrics_array[AVG_DISPLACEMENT_ERROR_IDX];
        if(current_ade > 0.0f && env->reward_ade != 0.0f) {
            float ade_reward = env->reward_ade * current_ade;
            env->rewards[i] += ade_reward;
            record_reward_component(env, i, REWARD_COMPONENT_ADE, ade_reward);
        }
        env->logs[i].avg_displacement_error = current_ade;
    }

    if (env->num_exit_orders > 0 && env->timestep < env->scenario_length) update_exit_orders(env);
    update_priority_tracker(env, 0, &actor_grid);
    record_replay_trajectories(env);

    compute_observations(env, &actor_grid);
    apply_safety_penalties(env, &actor_grid);
    free_actor_observation_grid(&actor_grid);

    if (env->timestep == env->scenario_length) {
        add_log(env);
        if (env->export_replay_enabled && env->export_log.traj_x) saveReplayToFile(env);
    }
}

const Color STONE_GRAY = (Color){80, 80, 80, 255};
const Color PUFF_RED = (Color){187, 0, 0, 255};
const Color PUFF_CYAN = (Color){0, 187, 187, 255};
const Color PUFF_WHITE = (Color){241, 241, 241, 241};
const Color PUFF_BACKGROUND = (Color){6, 24, 24, 255};
const Color PUFF_BACKGROUND2 = (Color){18, 72, 72, 255};
const Color LIGHTGREEN = (Color){152, 255, 152, 255};

typedef struct AgentLabel {
    Vector2 screen_pos;
    float speed_kph;
    int agent_index;  // Observation row, independent of the order actors are drawn.
    bool visible;
} AgentLabel;

enum { HIGHLIGHT_NONE, HIGHLIGHT_MAIN_ROAD_APPROACH, HIGHLIGHT_PRIORITY_CONFLICT };

typedef struct { int index, signed_yield; } PriorityViewArea;

// Policy visits retain their entry gate. For replay vehicles recover the entry
// from recorded poses, so turning inside the junction cannot change their role.
static int priority_view_on_main_road(const Drive* env, int index, int actor) {
    const PriorityVisit* visit = priority_find_visit(&env->priority_tracker->areas[index], actor);
    if (visit) return visit->role == PRIORITY_MAIN;
    const PriorityShape* shape = &priority_shapes[index];
    const Entity* car = &env->entities[actor];
    float x = car->x, y = car->y, hx = car->heading_x, hy = car->heading_y;
    int seed = 1;
    int t = env->timestep;
    if (!car->active_agent && car->traj_heading && t >= env->init_steps && t < car->array_size &&
        priority_valid_replay_sample(car, t)) {
        while (t > env->init_steps && priority_valid_replay_sample(car, t-1) &&
               priority_inside(shape, car->traj_x[t-1], car->traj_y[t-1])) t--;
        x = car->traj_x[t];
        y = car->traj_y[t];
        hx = cosf(car->traj_heading[t]);
        hy = sinf(car->traj_heading[t]);
        double entry, leave;
        if (t > env->init_steps && priority_valid_replay_sample(car, t-1) &&
            priority_clip_segment_from(shape, car->traj_x[t-1], car->traj_y[t-1], x, y, 0, &entry, &leave)) {
            x = car->traj_x[t-1] + entry * (x - car->traj_x[t-1]);
            y = car->traj_y[t-1] + entry * (y - car->traj_y[t-1]);
            seed = 0;
        }
    }
    int gate = priority_gate_at(shape, x, y, hx, hy, seed);
    return gate >= 0 && priority_role(env, gate) == PRIORITY_MAIN;
}

static inline void highlight_main_road_approaches(Drive* env, const PriorityViewArea* areas,
                                                 int area_count, uint8_t* highlights) {
    const PriorityVisit yielding = {.role=PRIORITY_YIELD, .gate=-1};
    int count = env->active_agent_count + env->expert_static_car_count;
    for (int i = 0; i < count; i++) {
        int actor = i < env->active_agent_count ? env->active_agent_indices[i] :
            env->expert_static_car_indices[i - env->active_agent_count];
        const Entity* car = &env->entities[actor];
        if (highlights[actor] != HIGHLIGHT_NONE || !priority_valid_vehicle(car)) continue;
        double reach = priority_lookahead_distance(car);
        double radius = reach + 4; // Allow the same lane projection offset as the reward.
        double closest_remaining = -1;
        int main_road = 0;
        for (int j = 0; j < area_count; j++) {
            const PriorityShape* shape = &priority_shapes[areas[j].index];
            if (car->x + radius < shape->xmin || car->x - radius > shape->xmax ||
                car->y + radius < shape->ymin || car->y - radius > shape->ymax) continue;
            if (priority_inside(shape, car->x, car->y)) {
                if (priority_view_on_main_road(env, areas[j].index, actor)) continue;
                main_road = 0;
                break;
            }
            const PriorityPath* path = priority_project_vehicle_path(env, shape, car, reach, &yielding, PRIORITY_CORRIDOR);
            if (!path || path->entry_gate < 0) continue;
            int main = areas[j].signed_yield && priority_role(env, path->entry_gate) == PRIORITY_MAIN;
            if (path->remaining_at_entry > closest_remaining ||
                (path->remaining_at_entry == closest_remaining && !main)) {
                closest_remaining = path->remaining_at_entry;
                main_road = main;
            }
        }
        if (main_road) highlights[actor] = HIGHLIGHT_MAIN_ROAD_APPROACH;
    }
}

typedef struct Client Client;
struct Client {
    float width;
    float height;
    Texture2D puffers;
    Vector3 camera_target;
    float camera_zoom;
    Camera3D camera;
    Model cars[6];
    int car_assignments[MAX_AGENTS];  // To keep car model assignments consistent per vehicle
    const Color* agent_colors;  // Optional top-down colors, indexed by observation row.
    uint8_t* priority_highlights;  // Optional top-down overlay, indexed by actor ID.
    Vector3 default_camera_position;
    Vector3 default_camera_target;
};

Client* make_client(Drive* env){
    Client* client = (Client*)calloc(1, sizeof(Client));
    client->width = 1280;
    client->height = 704;
    SetConfigFlags(FLAG_MSAA_4X_HINT);
    InitWindow(client->width, client->height, "PufferLib Ray GPU Drive");
    SetTargetFPS(30);
    client->puffers = LoadTexture("resources/puffers_128.png");
    client->cars[0] = LoadModel("resources/drive/RedCar.glb");
    client->cars[1] = LoadModel("resources/drive/WhiteCar.glb");
    client->cars[2] = LoadModel("resources/drive/BlueCar.glb");
    client->cars[3] = LoadModel("resources/drive/YellowCar.glb");
    client->cars[4] = LoadModel("resources/drive/GreenCar.glb");
    client->cars[5] = LoadModel("resources/drive/GreyCar.glb");
    for (int i = 0; i < MAX_AGENTS; i++) {
        client->car_assignments[i] = (rand() % 4) + 1;
    }
    // Get initial target position from first active agent
    Vector3 target_pos = {
        0,
        0,  // Y is up
        1   // Z is depth
    };

    // Set up camera to look at target from above and behind
    client->default_camera_position = (Vector3){
        0,           // Same X as target
        120.0f,   // 20 units above target
        175.0f    // 20 units behind target
    };
    client->default_camera_target = target_pos;
    client->camera.position = client->default_camera_position;
    client->camera.target = client->default_camera_target;
    client->camera.up = (Vector3){ 0.0f, -1.0f, 0.0f };  // Y is up
    client->camera.fovy = 45.0f;
    client->camera.projection = CAMERA_PERSPECTIVE;
    client->camera_zoom = 1.0f;
    return client;
}

// Camera control functions
void handle_camera_controls(Client* client) {
    static Vector2 prev_mouse_pos = {0};
    static bool is_dragging = false;
    float camera_move_speed = 0.5f;

    // Handle mouse drag for camera movement
    if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
        prev_mouse_pos = GetMousePosition();
        is_dragging = true;
    }

    if (IsMouseButtonReleased(MOUSE_BUTTON_LEFT)) {
        is_dragging = false;
    }

    if (is_dragging) {
        Vector2 current_mouse_pos = GetMousePosition();
        Vector2 delta = {
            (current_mouse_pos.x - prev_mouse_pos.x) * camera_move_speed,
            -(current_mouse_pos.y - prev_mouse_pos.y) * camera_move_speed
        };

        // Update camera position (only X and Y)
        client->camera.position.x += delta.x;
        client->camera.position.y += delta.y;

        // Update camera target (only X and Y)
        client->camera.target.x += delta.x;
        client->camera.target.y += delta.y;

        prev_mouse_pos = current_mouse_pos;
    }

    // Handle mouse wheel for zoom
    float wheel = GetMouseWheelMove();
    if (wheel != 0) {
        float zoom_factor = 1.0f - (wheel * 0.1f);
        // Calculate the current direction vector from target to position
        Vector3 direction = {
            client->camera.position.x - client->camera.target.x,
            client->camera.position.y - client->camera.target.y,
            client->camera.position.z - client->camera.target.z
        };

        // Scale the direction vector by the zoom factor
        direction.x *= zoom_factor;
        direction.y *= zoom_factor;
        direction.z *= zoom_factor;

        // Update the camera position based on the scaled direction
        client->camera.position.x = client->camera.target.x + direction.x;
        client->camera.position.y = client->camera.target.y + direction.y;
        client->camera.position.z = client->camera.target.z + direction.z;
    }
}

void draw_agent_obs(Drive* env, int agent_index, int mode, int obs_only, int lasers){
    // Diamond dimensions
    float diamond_height = 3.0f;    // Total height of diamond
    float diamond_width = 1.5f;     // Width of diamond
    float diamond_z = 8.0f;         // Base Z position

    // Define diamond points
    Vector3 top_point = (Vector3){0.0f, 0.0f, diamond_z + diamond_height/2};     // Top point
    Vector3 bottom_point = (Vector3){0.0f, 0.0f, diamond_z - diamond_height/2};  // Bottom point
    Vector3 front_point = (Vector3){0.0f, diamond_width/2, diamond_z};           // Front point
    Vector3 back_point = (Vector3){0.0f, -diamond_width/2, diamond_z};           // Back point
    Vector3 left_point = (Vector3){-diamond_width/2, 0.0f, diamond_z};           // Left point
    Vector3 right_point = (Vector3){diamond_width/2, 0.0f, diamond_z};           // Right point

    // Draw the diamond faces
    // Top pyramid

    if(mode ==0){
        DrawTriangle3D(top_point, front_point, right_point, PUFF_CYAN);    // Front-right face
        DrawTriangle3D(top_point, right_point, back_point, PUFF_CYAN);     // Back-right face
        DrawTriangle3D(top_point, back_point, left_point, PUFF_CYAN);      // Back-left face
        DrawTriangle3D(top_point, left_point, front_point, PUFF_CYAN);     // Front-left face

        // Bottom pyramid
        DrawTriangle3D(bottom_point, right_point, front_point, PUFF_CYAN); // Front-right face
        DrawTriangle3D(bottom_point, back_point, right_point, PUFF_CYAN);  // Back-right face
        DrawTriangle3D(bottom_point, left_point, back_point, PUFF_CYAN);   // Back-left face
        DrawTriangle3D(bottom_point, front_point, left_point, PUFF_CYAN);  // Front-left face
    }
    if(!IsKeyDown(KEY_LEFT_CONTROL) && obs_only==0){
        return;
    }

    int ego_dim = drive_ego_features(env->dynamics_model);
    int max_obs = drive_observation_size(env);
    float (*observations)[max_obs] = (float(*)[max_obs])env->observations;
    float* agent_obs = &observations[agent_index][0];
    // self
    int active_idx = env->active_agent_indices[agent_index];
    float heading_self_x = env->entities[active_idx].heading_x;
    float heading_self_y = env->entities[active_idx].heading_y;
    float px = env->entities[active_idx].x;
    float py = env->entities[active_idx].y;
    // draw goal
    float goal_x = agent_obs[EGO_GOAL_START] * 200;
    float goal_y = agent_obs[EGO_GOAL_START + 1] * 200;
    if(mode == 0 ){
        DrawSphere((Vector3){goal_x, goal_y, 1}, 0.5f, LIGHTGREEN);
        DrawCircle3D((Vector3){goal_x, goal_y, 0.1f}, env->goal_radius, (Vector3){0, 0, 1}, 90.0f, Fade(LIGHTGREEN, 0.3f));
    }

    if (mode == 1){
        float goal_x_world = px + (goal_x * heading_self_x - goal_y*heading_self_y);
        float goal_y_world = py + (goal_x * heading_self_y + goal_y*heading_self_x);
        DrawSphere((Vector3){goal_x_world, goal_y_world, 1}, 0.5f, LIGHTGREEN);
        DrawCircle3D((Vector3){goal_x_world, goal_y_world, 0.1f}, env->goal_radius, (Vector3){0, 0, 1}, 90.0f, Fade(LIGHTGREEN, 0.3f));
    }
    // First draw other agent observations
    int obs_idx = ego_dim;  // Start after ego obs
    for(int j = 0; j < MAX_VISIBLE_AGENTS - 1; j++) {
        if(agent_obs[obs_idx] == 0 || agent_obs[obs_idx + 1] == 0) {
            obs_idx += 7;  // Move to next agent observation
            continue;
        }
        // Draw position of other agents
        float x = agent_obs[obs_idx] * 50;
        float y = agent_obs[obs_idx + 1] * 50;
        if(lasers && mode == 0){
            DrawLine3D(
                (Vector3){0, 0, 0},
                (Vector3){x, y, 1},
                ORANGE
            );
        }

        float partner_x = px + (x*heading_self_x - y*heading_self_y);
        float partner_y = py + (x*heading_self_y + y*heading_self_x);
        if(lasers && mode ==1){
            DrawLine3D(
                (Vector3){px, py, 1},
                (Vector3){partner_x,partner_y,1},
                ORANGE
            );
        }

        float half_width = 0.5*agent_obs[obs_idx + 2]*MAX_VEH_WIDTH;
        float half_len = 0.5*agent_obs[obs_idx + 3]*MAX_VEH_LEN;
        float theta_x = agent_obs[obs_idx + 4];
        float theta_y = agent_obs[obs_idx + 5];
        float partner_angle = atan2f(theta_y, theta_x);
        float cos_heading = cosf(partner_angle);
        float sin_heading = sinf(partner_angle);
        Vector3 corners[4] = {
            (Vector3){
                x + (half_len * cos_heading - half_width * sin_heading),
                y + (half_len * sin_heading + half_width * cos_heading),
                1
            },
            (Vector3){
                x + (half_len * cos_heading + half_width * sin_heading),
                y + (half_len * sin_heading - half_width * cos_heading),
                1
            },
           (Vector3){
                x + (-half_len * cos_heading + half_width * sin_heading),
                y + (-half_len * sin_heading - half_width * cos_heading),
                1
            },
           (Vector3){
                x + (-half_len * cos_heading - half_width * sin_heading),
                y + (-half_len * sin_heading + half_width * cos_heading),
                1
            },
        };

        if(mode ==0){
            for (int j = 0; j < 4; j++) {
                DrawLine3D(corners[j], corners[(j+1)%4], ORANGE);
            }
        }

        if(mode ==1){
            Vector3 world_corners[4];
            for (int j = 0; j < 4; j++) {
                float lx = corners[j].x;
                float ly = corners[j].y;

                world_corners[j].x = px + (lx * heading_self_x - ly * heading_self_y);
                world_corners[j].y = py + (lx * heading_self_y + ly * heading_self_x);
                world_corners[j].z = 1;
            }
            for (int j = 0; j < 4; j++) {
                DrawLine3D(world_corners[j], world_corners[(j+1)%4], ORANGE);
            }
        }

        // draw an arrow above the car pointing in the direction that the partner is going
        float arrow_length = 7.5f;
        float arrow_x = x + arrow_length*cosf(partner_angle);
        float arrow_y = y + arrow_length*sinf(partner_angle);
        float arrow_x_world;
        float arrow_y_world;
        if(mode ==0){
            DrawLine3D((Vector3){x, y, 1}, (Vector3){arrow_x, arrow_y, 1}, PUFF_WHITE);
        }
        if(mode == 1){
            arrow_x_world = px + (arrow_x * heading_self_x - arrow_y*heading_self_y);
            arrow_y_world = py + (arrow_x * heading_self_y + arrow_y*heading_self_x);
            DrawLine3D((Vector3){partner_x, partner_y, 1}, (Vector3){arrow_x_world, arrow_y_world, 1}, PUFF_WHITE);
        }
        // Calculate perpendicular offsets for arrow head
        float arrow_size = 2.0f;  // Size of the arrow head
        float dx = arrow_x - x;
        float dy = arrow_y - y;
        float length = sqrtf(dx*dx + dy*dy);
        if (length > 0) {
            // Normalize direction vector
            dx /= length;
            dy /= length;

            // Calculate perpendicular vector

            float perp_x = -dy * arrow_size;
            float perp_y = dx * arrow_size;

            float arrow_x_end1 = arrow_x - dx*arrow_size + perp_x;
            float arrow_y_end1 = arrow_y - dy*arrow_size + perp_y;
            float arrow_x_end2 = arrow_x - dx*arrow_size - perp_x;
            float arrow_y_end2 = arrow_y - dy*arrow_size - perp_y;

            // Draw the two lines forming the arrow head
            if(mode ==0){
                DrawLine3D(
                    (Vector3){arrow_x, arrow_y, 1},
                    (Vector3){arrow_x_end1, arrow_y_end1, 1},
                    PUFF_WHITE
                );
                DrawLine3D(
                    (Vector3){arrow_x, arrow_y, 1},
                    (Vector3){arrow_x_end2, arrow_y_end2, 1},
                    PUFF_WHITE
                );
            }

            if(mode==1){
                float arrow_x_end1_world = px + (arrow_x_end1 * heading_self_x - arrow_y_end1*heading_self_y);
                float arrow_y_end1_world = py + (arrow_x_end1 * heading_self_y + arrow_y_end1*heading_self_x);
                float arrow_x_end2_world = px + (arrow_x_end2 * heading_self_x - arrow_y_end2*heading_self_y);
                float arrow_y_end2_world = py + (arrow_x_end2 * heading_self_y + arrow_y_end2*heading_self_x);
                DrawLine3D(
                    (Vector3){arrow_x_world, arrow_y_world, 1},
                    (Vector3){arrow_x_end1_world, arrow_y_end1_world, 1},
                    PUFF_WHITE
                );
                DrawLine3D(
                    (Vector3){arrow_x_world, arrow_y_world, 1},
                    (Vector3){arrow_x_end2_world, arrow_y_end2_world, 1},
                    PUFF_WHITE
                );

            }
        }

        obs_idx += 7;  // Move to next agent observation (7 values per agent)
    }
    // Then draw map observations
    int map_start_idx = ego_dim + 7*(MAX_VISIBLE_AGENTS - 1);  // Start after agent observations
    for(int k = 0; k < MAX_ROAD_SEGMENT_OBSERVATIONS; k++) {  // Loop through potential map entities
        int entity_idx = map_start_idx + k*7;
        if(agent_obs[entity_idx] == 0 && agent_obs[entity_idx + 1] == 0){
            continue;
        }
        Color lineColor = BLUE;  // Default color
        int entity_type = (int)agent_obs[entity_idx + 6];
        // Choose color based on entity type
        if(entity_type+4 != ROAD_EDGE){
            continue;
        }
        lineColor = PUFF_CYAN;
        // For road segments, draw line between start and end points
        float x_middle = agent_obs[entity_idx] * 50;
        float y_middle = agent_obs[entity_idx + 1] * 50;
        float rel_angle_x = (agent_obs[entity_idx + 4]);
        float rel_angle_y = (agent_obs[entity_idx + 5]);
        float rel_angle = atan2f(rel_angle_y, rel_angle_x);
        float segment_length = agent_obs[entity_idx + 2] * MAX_ROAD_SEGMENT_LENGTH;
        // Calculate endpoint using the relative angle directly
        // Calculate endpoint directly
        float x_start = x_middle - segment_length*cosf(rel_angle);
        float y_start = y_middle - segment_length*sinf(rel_angle);
        float x_end = x_middle + segment_length*cosf(rel_angle);
        float y_end = y_middle + segment_length*sinf(rel_angle);


        if(lasers && mode ==0){
            DrawLine3D((Vector3){0,0,0}, (Vector3){x_middle, y_middle, 1}, lineColor);
        }

        if(mode ==1){
            float x_middle_world = px + (x_middle*heading_self_x - y_middle*heading_self_y);
            float y_middle_world = py + (x_middle*heading_self_y + y_middle*heading_self_x);
            float x_start_world = px + (x_start*heading_self_x - y_start*heading_self_y);
            float y_start_world = py + (x_start*heading_self_y + y_start*heading_self_x);
            float x_end_world = px + (x_end*heading_self_x - y_end*heading_self_y);
            float y_end_world = py + (x_end*heading_self_y + y_end*heading_self_x);
            DrawCube((Vector3){x_middle_world, y_middle_world, 1}, 0.5f, 0.5f, 0.5f, lineColor);
            DrawLine3D((Vector3){x_start_world, y_start_world, 1}, (Vector3){x_end_world, y_end_world, 1}, BLUE);
            if(lasers) DrawLine3D((Vector3){px,py,1}, (Vector3){x_middle_world, y_middle_world, 1}, lineColor);
        }
        if(mode ==0){
            DrawCube((Vector3){x_middle, y_middle, 1}, 0.5f, 0.5f, 0.5f, lineColor);
            DrawLine3D((Vector3){x_start, y_start, 1}, (Vector3){x_end, y_end, 1}, BLUE);
        }
    }
}

void draw_road_edge(Drive* env, float start_x, float start_y, float end_x, float end_y){
    Color CURB_TOP = (Color){220, 220, 220, 255};      // Top surface - lightest
    Color CURB_SIDE = (Color){180, 180, 180, 255};     // Side faces - medium
    Color CURB_BOTTOM = (Color){160, 160, 160, 255};
                    // Calculate curb dimensions
    float curb_height = 0.5f;  // Height of the curb
    float curb_width = 0.3f;   // Width/thickness of the curb
    float road_z = 0.2f;       // Ensure z-level for roads is below agents

    // Calculate direction vector between start and end
    Vector3 direction = {
        end_x - start_x,
        end_y - start_y,
        0.0f
    };

    // Calculate length of the segment
    float length = sqrtf(direction.x * direction.x + direction.y * direction.y);

    // Normalize direction vector
    Vector3 normalized_dir = {
        direction.x / length,
        direction.y / length,
        0.0f
    };

    // Calculate perpendicular vector for width
    Vector3 perpendicular = {
        -normalized_dir.y,
        normalized_dir.x,
        0.0f
    };

    // Calculate the four bottom corners of the curb
    Vector3 b1 = {
        start_x - perpendicular.x * curb_width/2,
        start_y - perpendicular.y * curb_width/2,
        road_z
    };
    Vector3 b2 = {
        start_x + perpendicular.x * curb_width/2,
        start_y + perpendicular.y * curb_width/2,
        road_z
    };
    Vector3 b3 = {
        end_x + perpendicular.x * curb_width/2,
        end_y + perpendicular.y * curb_width/2,
        road_z
    };
    Vector3 b4 = {
        end_x - perpendicular.x * curb_width/2,
        end_y - perpendicular.y * curb_width/2,
        road_z
    };

    // Draw the curb faces
    // Bottom face
    DrawTriangle3D(b1, b2, b3, CURB_BOTTOM);
    DrawTriangle3D(b1, b3, b4, CURB_BOTTOM);

    // Top face (raised by curb_height)
    Vector3 t1 = {b1.x, b1.y, b1.z + curb_height};
    Vector3 t2 = {b2.x, b2.y, b2.z + curb_height};
    Vector3 t3 = {b3.x, b3.y, b3.z + curb_height};
    Vector3 t4 = {b4.x, b4.y, b4.z + curb_height};
    DrawTriangle3D(t1, t3, t2, CURB_TOP);
    DrawTriangle3D(t1, t4, t3, CURB_TOP);

    // Side faces
    DrawTriangle3D(b1, t1, b2, CURB_SIDE);
    DrawTriangle3D(t1, t2, b2, CURB_SIDE);
    DrawTriangle3D(b2, t2, b3, CURB_SIDE);
    DrawTriangle3D(t2, t3, b3, CURB_SIDE);
    DrawTriangle3D(b3, t3, b4, CURB_SIDE);
    DrawTriangle3D(t3, t4, b4, CURB_SIDE);
    DrawTriangle3D(b4, t4, b1, CURB_SIDE);
    DrawTriangle3D(t4, t1, b1, CURB_SIDE);
}

void draw_scene(Drive* env, Client* client, int mode, int obs_only, int lasers, int show_grid, Camera3D camera, AgentLabel* labels, int max_labels, int* label_count){
   // Draw a grid to help with orientation
    // DrawGrid(20, 1.0f);
    DrawLine3D((Vector3){env->grid_map->top_left_x, env->grid_map->top_left_y, 0}, (Vector3){env->grid_map->bottom_right_x, env->grid_map->top_left_y, 0}, PUFF_CYAN);
    DrawLine3D((Vector3){env->grid_map->top_left_x, env->grid_map->bottom_right_y, 0}, (Vector3){env->grid_map->top_left_x, env->grid_map->top_left_y, 0}, PUFF_CYAN);
    DrawLine3D((Vector3){env->grid_map->bottom_right_x, env->grid_map->bottom_right_y, 0}, (Vector3){env->grid_map->bottom_right_x, env->grid_map->top_left_y, 0}, PUFF_CYAN);
    DrawLine3D((Vector3){env->grid_map->top_left_x, env->grid_map->bottom_right_y, 0}, (Vector3){env->grid_map->bottom_right_x, env->grid_map->bottom_right_y, 0}, PUFF_CYAN);
    for(int i = 0; i < env->num_objects; i++) {
        // Draw objects
        if(env->entities[i].type == VEHICLE || env->entities[i].type == PEDESTRIAN || env->entities[i].type == CYCLIST) {
            // Check if this vehicle is an active agent
            bool is_active_agent = false;
            bool is_static_car = false;
            int agent_index = -1;
            for(int j = 0; j < env->active_agent_count; j++) {
                if(env->active_agent_indices[j] == i) {
                    is_active_agent = true;
                    agent_index = j;
                    break;
                }
            }
            for(int j = 0; j < env->static_car_count; j++) {
                if(env->static_car_indices[j] == i) {
                    is_static_car = true;
                    break;
                }
            }

            Vector3 size = {
                env->entities[i].length,
                env->entities[i].width,
                env->entities[i].height
            };

            Vector3 position;
            float heading;
            position = (Vector3){
                env->entities[i].x,
                env->entities[i].y,
                1
            };
            heading = env->entities[i].heading;


            const char* show_ghost_car = getenv("SHOW_GHOST_CAR");
            if (is_active_agent && (!show_ghost_car || strcmp(show_ghost_car, "1") == 0)) {
                int traj_idx = env->timestep;
                if (traj_idx < 0) traj_idx = 0;
                if (traj_idx >= env->entities[i].array_size) {
                    traj_idx = env->entities[i].array_size - 1;
                }

                float ghost_heading = env->entities[i].traj_heading[traj_idx];
                float gx = env->entities[i].traj_x[traj_idx];
                float gy = env->entities[i].traj_y[traj_idx];
                Vector3 ghost_position = (Vector3){gx, gy, position.z};

                float ghost_cos = cosf(ghost_heading);
                float ghost_sin = sinf(ghost_heading);
                float ghost_half_len = env->entities[i].length * 0.5f;
                float ghost_half_width = env->entities[i].width * 0.5f;
                Vector3 ghost_corners[4] = {
                    (Vector3){
                        ghost_position.x + (ghost_half_len * ghost_cos - ghost_half_width * ghost_sin),
                        ghost_position.y + (ghost_half_len * ghost_sin + ghost_half_width * ghost_cos),
                        ghost_position.z
                    },
                    (Vector3){
                        ghost_position.x + (ghost_half_len * ghost_cos + ghost_half_width * ghost_sin),
                        ghost_position.y + (ghost_half_len * ghost_sin - ghost_half_width * ghost_cos),
                        ghost_position.z
                    },
                    (Vector3){
                        ghost_position.x + (-ghost_half_len * ghost_cos + ghost_half_width * ghost_sin),
                        ghost_position.y + (-ghost_half_len * ghost_sin - ghost_half_width * ghost_cos),
                        ghost_position.z
                    },
                    (Vector3){
                        ghost_position.x + (-ghost_half_len * ghost_cos - ghost_half_width * ghost_sin),
                        ghost_position.y + (-ghost_half_len * ghost_sin + ghost_half_width * ghost_cos),
                        ghost_position.z
                    },
                };
                Color ghost_color = Fade(PUFF_WHITE, 0.45f);
                for (int j = 0; j < 4; j++) {
                    DrawLine3D(ghost_corners[j], ghost_corners[(j+1)%4], ghost_color);
                }
                Vector3 ghost_arrow_end = {
                    ghost_position.x + ghost_cos * ghost_half_len * 1.5f,
                    ghost_position.y + ghost_sin * ghost_half_len * 1.5f,
                    ghost_position.z
                };
                DrawLine3D(ghost_position, ghost_arrow_end, ghost_color);
                DrawSphere(ghost_arrow_end, 0.15f, ghost_color);

                BoundingBox bounds = GetModelBoundingBox(client->cars[5]);
                Vector3 model_size = {
                    bounds.max.x - bounds.min.x,
                    bounds.max.y - bounds.min.y,
                    bounds.max.z - bounds.min.z
                };
                Vector3 scale = {
                    size.x / model_size.x,
                    size.y / model_size.y,
                    size.z / model_size.z
                };

                rlPushMatrix();
                rlTranslatef(ghost_position.x, ghost_position.y, ghost_position.z);
                rlRotatef(ghost_heading*RAD2DEG, 0.0f, 0.0f, 1.0f);
                Color ghost_tint = Fade(PUFF_WHITE, 0.35f);
                DrawModelEx(client->cars[5], (Vector3){0, 0, 0}, (Vector3){1, 0, 0}, 90.0f, scale, ghost_tint);
                rlPopMatrix();
            }

            // HIDE CARS ON RESPAWN - IMPORTANT TO KNOW VISUAL SETTING
            if((!is_active_agent && !is_static_car)){
                continue;
            }

            bool is_expert = (!is_active_agent) && (env->entities[i].mark_as_expert == 1);

            // Save current transform
            if(mode==1){
                int highlight = client->priority_highlights ? client->priority_highlights[i] : HIGHLIGHT_NONE;
                bool colored_agent = is_active_agent && client->agent_colors;
                if (colored_agent) position.z += .1f; // Above the road markings.
                if (is_expert && highlight == HIGHLIGHT_PRIORITY_CONFLICT) position.z += .1f; // Above crossing markings.
                float cos_heading = env->entities[i].heading_x;
                float sin_heading = env->entities[i].heading_y;

                // Calculate half dimensions
                float half_len = env->entities[i].length * 0.5f;
                float half_width = env->entities[i].width * 0.5f;

                // Calculate the four corners of the collision box
                Vector3 corners[4] = {
                    (Vector3){
                        position.x + (half_len * cos_heading - half_width * sin_heading),
                        position.y + (half_len * sin_heading + half_width * cos_heading),
                        position.z
                    },


                    (Vector3){
                        position.x + (half_len * cos_heading + half_width * sin_heading),
                        position.y + (half_len * sin_heading - half_width * cos_heading),
                        position.z
                    },
                   (Vector3){
                        position.x + (-half_len * cos_heading + half_width * sin_heading),
                        position.y + (-half_len * sin_heading - half_width * cos_heading),
                        position.z
                    },
                   (Vector3){
                        position.x + (-half_len * cos_heading - half_width * sin_heading),
                        position.y + (-half_len * sin_heading + half_width * cos_heading),
                        position.z
                    },


                };

                if(agent_index == env->human_agent_idx) {
                    draw_agent_obs(env, agent_index, mode, obs_only, lasers);
                }
                if((obs_only ||  IsKeyDown(KEY_LEFT_CONTROL)) && agent_index != env->human_agent_idx){
                    continue;
                }

                // --- Draw the car  ---
                Color car_color = GRAY;              // default for static
                if (is_expert) car_color = GOLD;      // expert replay
                if (is_active_agent) car_color = BLUE; // policy-controlled
                if (colored_agent) {
                    // Keep the body identifiable when a status overrides the outline.
                    car_color = client->agent_colors[agent_index];
                    DrawTriangle3D(corners[0], corners[2], corners[1], car_color);
                    DrawTriangle3D(corners[0], corners[3], corners[2], car_color);
                }
                if (is_active_agent && env->entities[i].collision_state > 0) car_color = RED;
                if (highlight == HIGHLIGHT_MAIN_ROAD_APPROACH) car_color = GREEN;
                if (highlight == HIGHLIGHT_PRIORITY_CONFLICT) {
                    car_color = (Color){139, 0, 0, 255};
                    if (is_expert) {
                        DrawTriangle3D(corners[0], corners[2], corners[1], car_color);
                        DrawTriangle3D(corners[0], corners[3], corners[2], car_color);
                    }
                }
                rlSetLineWidth(3.0f);
                for (int j = 0; j < 4; j++) {
                    DrawLine3D(corners[j], corners[(j+1)%4], car_color);
                }
                // --- Draw a heading arrow pointing forward ---
                Vector3 arrowStart = position;
                Vector3 arrowEnd = {
                    position.x + cos_heading * half_len * 1.5f, // extend arrow beyond car
                    position.y + sin_heading * half_len * 1.5f,
                    position.z
                };

                Color arrow_color = colored_agent && !env->entities[i].collision_state && highlight == HIGHLIGHT_NONE
                    ? WHITE : car_color;
                DrawLine3D(arrowStart, arrowEnd, arrow_color);
                DrawSphere(arrowEnd, 0.2f, arrow_color);  // arrow tip
            }
            else {
                rlPushMatrix();
                // Translate to position, rotate around Y axis, then draw
                rlTranslatef(position.x, position.y, position.z);
                rlRotatef(heading*RAD2DEG, 0.0f, 0.0f, 1.0f);  // Convert radians to degrees
                // Determine color based on status
                Color object_color = PUFF_BACKGROUND2;  // fill color unused for model tint
                Color outline_color = PUFF_CYAN;        // not used for model tint
                Model car_model = client->cars[5];
                if(is_active_agent){
                    car_model = client->cars[client->car_assignments[i %64]];
                }
                if(agent_index == env->human_agent_idx){
                    object_color = PUFF_CYAN;
                    outline_color = PUFF_WHITE;
                }
                if(is_active_agent && env->entities[i].collision_state > 0) {
                    car_model = client->cars[0];  // Collided agent
                }
                // Draw obs for human selected agent
                if(agent_index == env->human_agent_idx && !env->entities[agent_index].metrics_array[REACHED_GOAL_IDX]) {
                    draw_agent_obs(env, agent_index, mode, obs_only, lasers);
                }
                // Draw cube for cars static and active
                // Calculate scale factors based on desired size and model dimensions

                BoundingBox bounds = GetModelBoundingBox(car_model);
                Vector3 model_size = {
                    bounds.max.x - bounds.min.x,
                    bounds.max.y - bounds.min.y,
                    bounds.max.z - bounds.min.z
                };
                Vector3 scale = {
                    size.x / model_size.x,
                    size.y / model_size.y,
                    size.z / model_size.z
                };
                if((obs_only ||  IsKeyDown(KEY_LEFT_CONTROL)) && agent_index != env->human_agent_idx){
                    rlPopMatrix();
                    continue;
                }

                if (is_expert && size.x * size.y <= 0.300001f && size.z < 1.0f) {
                    // Small stationary objects use their real box, without a vehicle model.
                    Vector3 center = {0, 0, size.z / 2.0f - position.z};
                    DrawCube(center, size.x, size.y, size.z, GRAY);
                    DrawCubeWires(center, size.x, size.y, size.z, DARKGRAY);
                    rlPopMatrix();
                    continue;
                }
                DrawModelEx(car_model, (Vector3){0, 0, 0}, (Vector3){1, 0, 0}, 90.0f, scale, WHITE);
                {
                    float cos_heading = env->entities[i].heading_x;
                    float sin_heading = env->entities[i].heading_y;
                    float half_len = env->entities[i].length * 0.5f;
                    float half_width = env->entities[i].width * 0.5f;
                    Vector3 corners[4] = {
                        (Vector3){ 0 + ( half_len * cos_heading - half_width * sin_heading), 0 + ( half_len * sin_heading + half_width * cos_heading), 0 },
                        (Vector3){ 0 + ( half_len * cos_heading + half_width * sin_heading), 0 + ( half_len * sin_heading - half_width * cos_heading), 0 },
                        (Vector3){ 0 + (-half_len * cos_heading + half_width * sin_heading), 0 + (-half_len * sin_heading - half_width * cos_heading), 0 },
                        (Vector3){ 0 + (-half_len * cos_heading - half_width * sin_heading), 0 + (-half_len * sin_heading + half_width * cos_heading), 0 },
                    };
                    Color wire_color = GRAY;                 // static
                    if (!is_active_agent && env->entities[i].mark_as_expert == 1) wire_color = GOLD;  // expert replay
                    if (is_active_agent) wire_color = BLUE;   // policy
                    if (is_active_agent && env->entities[i].collision_state > 0) wire_color = RED;
                    rlSetLineWidth(2.0f);
                    for (int j = 0; j < 4; j++) {
                        DrawLine3D(corners[j], corners[(j+1)%4], wire_color);
                    }
                }
                rlPopMatrix();
            }

            // FPV Camera Control
            if(IsKeyDown(KEY_SPACE) && env->human_agent_idx== agent_index){
                if(env->entities[agent_index].metrics_array[REACHED_GOAL_IDX]){
                    env->human_agent_idx = rand() % env->active_agent_count;
                }
                Vector3 camera_position = (Vector3){
                        position.x - (25.0f * cosf(heading)),
                        position.y - (25.0f * sinf(heading)),
                        position.z + 15
                };

                Vector3 camera_target = (Vector3){
                    position.x + 40.0f * cosf(heading),
                    position.y + 40.0f * sinf(heading),
                    position.z - 5.0f
                };
                client->camera.position = camera_position;
                client->camera.target = camera_target;
                client->camera.up = (Vector3){0, 0, 1};
            }
            if(IsKeyReleased(KEY_SPACE)){
                client->camera.position = client->default_camera_position;
                client->camera.target = client->default_camera_target;
                client->camera.up = (Vector3){0, 0, 1};
            }
            // Draw goal position for active agents

            if(!is_active_agent || env->entities[i].valid == 0) {
                continue;
            }
            if(!IsKeyDown(KEY_LEFT_CONTROL) && obs_only==0 && !env->entities[i].reached_final_goal){
                DrawSphere((Vector3){
                    env->entities[i].goal_position_x,
                    env->entities[i].goal_position_y,
                    1
                }, 0.5f, DARKGREEN);

                DrawCircle3D((Vector3){
                    env->entities[i].goal_position_x,
                    env->entities[i].goal_position_y,
                    0.1f
                }, env->goal_radius, (Vector3){0, 0, 1}, 90.0f, Fade(LIGHTGREEN, 0.3f));
            }

            int show_speed = getenv("SHOW_SPEED") == NULL || strcmp(getenv("SHOW_SPEED"), "1") == 0;

            if (show_speed && !env->entities[i].reached_final_goal && labels && label_count && (*label_count) < max_labels) {
                Vector3 label_world = {
                    position.x,
                    position.y,
                    position.z + size.z + 0.5f
                };
                Vector2 screen_pos = GetWorldToScreen(label_world, camera);
                float viewport_width = (client && client->width > 0) ? client->width : (float)GetScreenWidth();
                float viewport_height = (client && client->height > 0) ? client->height : (float)GetScreenHeight();
                if (screen_pos.x >= 0 && screen_pos.x <= viewport_width &&
                    screen_pos.y >= 0 && screen_pos.y <= viewport_height) {
                    float speed_mps = sqrtf(env->entities[i].vx * env->entities[i].vx +
                                            env->entities[i].vy * env->entities[i].vy);
                    labels[*label_count].screen_pos = screen_pos;
                    labels[*label_count].speed_kph = speed_mps * 3.6f;
                    labels[*label_count].agent_index = agent_index;
                    labels[*label_count].visible = true;
                    (*label_count)++;
                }
            }
        }
    }
    // Draw immutable geometry with this environment's traffic-light state.
    for (int i = 0; i < env->num_roads; i++) {
        int road_type = effective_road_type(env, &env->static_road_entities[i]);
        if (road_type == NONE) continue;
        for(int j = 0; j < env->static_road_entities[i].array_size - 1; j++) {
            Vector3 start = {
                env->static_road_entities[i].traj_x[j],
                env->static_road_entities[i].traj_y[j],
                1
            };
            Vector3 end = {
                env->static_road_entities[i].traj_x[j + 1],
                env->static_road_entities[i].traj_y[j + 1],
                1
            };
            if(road_type == ROAD_EDGE){
                draw_road_edge(env, start.x, start.y, end.x, end.y);
            } else if (road_type == STOP_SIGN) {
                DrawLine3D(start, end, RED);
            } else if (road_type == RIGHT_HAND_STOP_LINE) {
                DrawLine3D(start, end, (Color){255, 182, 193, 255});
            } else if (road_type == CROSSWALK) {
                DrawLine3D(start, end, YELLOW);
            } else if (road_type == TRAFFIC_LIGHT_STOP_LINE) {
                DrawLine3D(start, end, traffic_light_render_color(road_traffic_light_color(env, &env->static_road_entities[i])));
            } else if (road_type == ROAD_LANE) {
                DrawLine3D(start, end, GRAY);
            }
        }
    }
    if(show_grid) {
    // Draw grid cells using the stored bounds
    float grid_start_x = env->grid_map->top_left_x;
    float grid_start_y = env->grid_map->bottom_right_y;
    for(int i = 0; i < env->grid_map->grid_cols; i++) {
        for(int j = 0; j < env->grid_map->grid_rows; j++) {
            float x = grid_start_x + i*GRID_CELL_SIZE;
            float y = grid_start_y + j*GRID_CELL_SIZE;
            DrawCubeWires(
                (Vector3){x + GRID_CELL_SIZE/2, y + GRID_CELL_SIZE/2, 1},
                GRID_CELL_SIZE, GRID_CELL_SIZE, 0.1f, PUFF_BACKGROUND2);
        }
        }
    }
}

void saveTopDownImage(Drive* env, Client* client, const char *filename, RenderTexture2D target, int map_height, int obs, int lasers, int trajectories, int frame_count, float* path, int log_trajectories, int show_grid){
    // Top-down orthographic camera
    Camera3D camera = {0};
    camera.position = (Vector3){ 0.0f, 0.0f, 500.0f };  // above the scene
    camera.target   = (Vector3){ 0.0f, 0.0f, 0.0f };  // look at origin
    camera.up       = (Vector3){ 0.0f, -1.0f, 0.0f };
    camera.fovy     = map_height;
    camera.projection = CAMERA_ORTHOGRAPHIC;
    Color road = (Color){35, 35, 37, 255};

    BeginTextureMode(target);
        ClearBackground(road);
        BeginMode3D(camera);
            rlEnableDepthTest();

            // Draw log trajectories FIRST (in background at lower Z-level)
            if(log_trajectories){
                for(int i=0; i<env->active_agent_count;i++){
                    int idx = env->active_agent_indices[i];
                    for(int j=0; j<env->entities[idx].array_size;j++){
                        float x = env->entities[idx].traj_x[j];
                        float y = env->entities[idx].traj_y[j];
                        float valid = env->entities[idx].traj_valid[j];
                        if(!valid) continue;
                        DrawSphere((Vector3){x,y,0.5f}, 0.3f, Fade(LIGHTGREEN, 0.6f));
                    }
                }
            }

            // Draw current path trajectories SECOND (slightly higher than log trajectories)
            if(trajectories){
                for(int i=0; i<frame_count; i++){
                    DrawSphere((Vector3){path[i*2], path[i*2 +1], 0.8f}, 0.5f, YELLOW);
                }
            }

            // Draw main scene LAST (on top)
            draw_scene(env, client, 1, obs, lasers, show_grid, camera, NULL, 0, NULL);

        EndMode3D();
    EndTextureMode();

    // save to file
    Image img = LoadImageFromTexture(target.texture);
    ImageFlipVertical(&img);
    ExportImage(img, filename);
    UnloadImage(img);
}


void c_render(Drive* env) {
    if (env->client == NULL) {
        env->client = make_client(env);
    }
    Client* client = env->client;
    AgentLabel labels[MAX_AGENTS] = {0};
    int label_count = 0;
    BeginDrawing();
    Color road = (Color){35, 35, 37, 255};
    ClearBackground(road);
    BeginMode3D(client->camera);
    handle_camera_controls(env->client);
    draw_scene(env, client, 0, 0, 0, 0, client->camera, labels, MAX_AGENTS, &label_count);
    EndMode3D();
    for (int i = 0; i < label_count; i++) {
        if (!labels[i].visible) continue;
        DrawText(
            TextFormat("%.0f km/h", labels[i].speed_kph),
            (int)labels[i].screen_pos.x,
            (int)labels[i].screen_pos.y,
            20,
            RED
        );
    }
    // Draw debug info
    DrawText(TextFormat("Camera Position: (%.2f, %.2f, %.2f)",
        client->camera.position.x,
        client->camera.position.y,
        client->camera.position.z), 10, 10, 20, PUFF_WHITE);
    DrawText(TextFormat("Camera Target: (%.2f, %.2f, %.2f)",
        client->camera.target.x,
        client->camera.target.y,
        client->camera.target.z), 10, 30, 20, PUFF_WHITE);
    DrawText(TextFormat("Timestep: %d", env->timestep), 10, 50, 20, PUFF_WHITE);
    // acceleration & steering
    int human_idx = env->active_agent_indices[env->human_agent_idx];
    DrawText(TextFormat("Controlling Agent: %d", env->human_agent_idx), 10, 70, 20, PUFF_WHITE);
    DrawText(TextFormat("Agent Index: %d", human_idx), 10, 90, 20, PUFF_WHITE);
    // Controls help
    DrawText("Controls: W/S - Accelerate/Brake, A/D - Steer, 1-4 - Switch Agent",
             10, client->height - 30, 20, PUFF_WHITE);
    // acceleration & steering
    if (env->action_type == 1) { // continuous (float)
        float (*action_array_f)[2] = (float(*)[2])env->actions;
        DrawText(TextFormat("Acceleration: %.2f", action_array_f[env->human_agent_idx][0]), 10, 110, 20, PUFF_WHITE);
        DrawText(TextFormat("Steering: %.2f", action_array_f[env->human_agent_idx][1]), 10, 130, 20, PUFF_WHITE);
    } else { // discrete (int)
        int (*action_array)[2] = (int(*)[2])env->actions;
        DrawText(TextFormat("Acceleration: %d", action_array[env->human_agent_idx][0]), 10, 110, 20, PUFF_WHITE);
        DrawText(TextFormat("Steering: %d", action_array[env->human_agent_idx][1]), 10, 130, 20, PUFF_WHITE);
    }
    DrawText(TextFormat("Grid Rows: %d", env->grid_map->grid_rows), 10, 150, 20, PUFF_WHITE);
    DrawText(TextFormat("Grid Cols: %d", env->grid_map->grid_cols), 10, 170, 20, PUFF_WHITE);
    EndDrawing();
}

void close_client(Client* client){
    for (int i = 0; i < 6; i++) {
        UnloadModel(client->cars[i]);
    }
    UnloadTexture(client->puffers);
    CloseWindow();
    free(client);
}
