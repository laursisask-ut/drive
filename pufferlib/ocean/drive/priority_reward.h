#ifndef DRIVE_PRIORITY_REWARD_H
#define DRIVE_PRIORITY_REWARD_H

typedef struct { float x, y; } PriorityPoint;
typedef struct { float x, y, dx, dy; int bar; } PriorityGate;
typedef struct { int vertex, vertices; } PriorityLoop;
typedef struct {
    int vertex, vertices, gate, gates;
    float xmin, ymin, xmax, ymax;
    int ring, ring_points, loop, loops;
    PriorityPoint* crosswalk; // Native road footprint, with padding applied by the geometry queries.
} PriorityShape;
typedef struct { int area, role; float ax, ay, bx, by; int64_t osm_id; } PriorityBar;
#include "tartu_priority_areas.h"

enum { PRIORITY_MAIN, PRIORITY_YIELD, PRIORITY_RIGHT, PRIORITY_SIGNAL };
typedef enum { PRIORITY_CORRIDOR, PRIORITY_EXIT_ORDER, PRIORITY_LEFT_TURN_CORRIDOR } PriorityCheck;
#define PRIORITY_AREAS (sizeof(priority_shapes) / sizeof(priority_shapes[0]))
#define PRIORITY_BARS (sizeof(priority_bars) / sizeof(priority_bars[0]))
#define PRIORITY_LOOKAHEAD_SECONDS 5.0
#define PRIORITY_MAX_LOOKAHEAD_SPEED (50.0 / 3.6) // m/s
#define PRIORITY_FULL_PENALTY_SECONDS 1.0
#define PRIORITY_MIN_LOOKAHEAD_METERS 5.0
#define PRIORITY_STOPPED_CORRIDOR_SCALE 0.25f
#define PRIORITY_MAIN_CORRIDOR_MAX_WIDTH 2.5f
#define PRIORITY_YIELD_CORRIDOR_MAX_WIDTH 2.0f
#define PRIORITY_CORRIDOR_MAX_LENGTH 7.0f

typedef struct {
    int actor, slot, gate, role;
    float charged_scale; // Largest fraction of the coefficient charged during this junction visit.
    double entered, exited; // Fractions of this step. A continuing visit entered before zero.
    int on_ring, joined_ring; // First circulating tick during this visit, or INT_MAX.
} PriorityVisit;
// A span retains its original direction for collinear overlaps after clipping.
typedef struct {
    double x, y, dx, dy, first, last;
    int exits;
    double remaining_at_first; // Lane distance budget at the start of the clipped span.
} PrioritySpan;
typedef struct {
    PrioritySpan* spans;
    int count, capacity;
    int entry_gate; // Closest reachable entry before filtering by priority.
    double remaining_at_entry;
    PriorityCheck check;
} PriorityPath;
typedef struct { int road, inside; double remaining; } PriorityPathLane;
typedef struct {
    PriorityPath path;
    PriorityPathLane* lanes;
    int count, capacity;
} PriorityPathSearch;
typedef struct {
    int debtor, blocker;
    double approach_reach;
    PriorityPath driven[2]; // In-junction movement since this debt was acquired.
    int crossed;
} PriorityDebt;
typedef struct {
    int debtor, blocker, step;
    bool visible_at_entry;
} PriorityOverlap;
typedef struct {
    PriorityVisit* visits;
    int count, capacity, enabled;
    PriorityDebt* debts;
    int debt_count, debt_capacity;
    PriorityOverlap* overlaps;
    int overlap_count, overlap_capacity;
} PriorityAreaState;
typedef struct {
    PriorityShape shape;
    const TrafficLightController* controller;
    int column; // Pedestrian column in the controller's phase table.
    int has_waiting_expert;
    int* charged_step; // Per policy slot, last occupied tick + 1 after a corridor penalty.
} PriorityCrosswalk;
typedef struct {
    double radius; // Half-diagonal of the laterally buffered body; zero for other actors.
    double replay_reach; // Conservative travel bound across five seconds of valid replay.
} CrosswalkPedestrian;
typedef struct PriorityTracker {
    PriorityAreaState areas[PRIORITY_AREAS];
    int road_for_bar[PRIORITY_BARS];
    unsigned char* corridor_blockers; // Current overlaps for the visualizer, indexed by actor.
    Graph* fork_alternatives;
    PriorityPathSearch path_search;
    PriorityPathSearch debt_search[2];
    PriorityCrosswalk* crosswalks;
    int crosswalk_count;
    CrosswalkPedestrian* pedestrians;
    double max_pedestrian_radius;
    double max_crosswalk_width;
    int has_junctions;
} PriorityTracker;

static void* priority_grow(void* data, int* capacity, size_t size) {
    *capacity = *capacity ? *capacity * 2 : 4;
    data = realloc(data, *capacity * size);
    if (!data) abort();
    return data;
}

#include "priority_crosswalk_geometry.h"

static int priority_inside(const PriorityShape* shape, float x, float y) {
    if (x < shape->xmin || x > shape->xmax || y < shape->ymin || y > shape->ymax) return 0;
    if (shape->crosswalk) return crosswalk_contains(shape, x, y, CROSSWALK_PADDING);
    const PriorityPoint* vertices = priority_vertices + shape->vertex;
    for (int curr = 0, prev = shape->vertices - 1; curr < shape->vertices; prev = curr++) {
        float dx = vertices[curr].x - vertices[prev].x, dy = vertices[curr].y - vertices[prev].y;
        if (dx * (y - vertices[prev].y) - dy * (x - vertices[prev].x) > .001f) return 0;
    }
    return 1;
}

static int priority_gate_at(const PriorityShape* shape, float x, float y, float hx, float hy, int seed) {
    int best = -1;
    float score = INFINITY;
    for (int idx = shape->gate; idx < shape->gate + shape->gates; idx++) {
        const PriorityGate* gate = &priority_gates[idx];
        float alignment = gate->dx * hx + gate->dy * hy;
        if (alignment < .35f) continue;
        float dx = x - gate->x, dy = y - gate->y;
        float along = seed ? fmaxf(0, dx * gate->dx + dy * gate->dy) : 0;
        dx -= along * gate->dx;
        dy -= along * gate->dy;
        float distance = dx * dx + dy * dy;
        if (distance > (seed ? 64 : 25)) continue;
        float cost = distance + 9 * (1 - alignment) + .01f * along * along;
        if (cost < score) { best = idx; score = cost; }
    }
    return best;
}

static int priority_gate(const PriorityShape* shape, const Entity* vehicle, float at, int seed) {
    float x = seed ? vehicle->x : vehicle->prev_x + at * (vehicle->x - vehicle->prev_x);
    float y = seed ? vehicle->y : vehicle->prev_y + at * (vehicle->y - vehicle->prev_y);
    return priority_gate_at(shape, x, y, vehicle->heading_x, vehicle->heading_y, seed);
}

static int priority_role(const Drive* env, int gate) {
    int bar = priority_gates[gate].bar;
    if (bar < 0) return PRIORITY_MAIN;
    int road = env->priority_tracker->road_for_bar[bar];
    if (road >= 0 && env->static_road_entities[road].type == TRAFFIC_LIGHT_STOP_LINE &&
        road_traffic_light_color(env, &env->static_road_entities[road]) != TRAFFIC_LIGHT_OFF)
        return PRIORITY_SIGNAL;
    return priority_bars[bar].role;
}

static int priority_on_ring(const PriorityShape* shape, float x, float y) {
    int inside = 0;
    // Even/odd includes the circulating lane surface and excludes its central island.
    for (int i = shape->loop; i < shape->loop + shape->loops; i++) {
        const PriorityLoop* loop = &priority_loops[i];
        const PriorityPoint* p = priority_loop_vertices + loop->vertex;
        for (int j = 0, k = loop->vertices - 1; j < loop->vertices; k = j++) {
            if ((p[j].y > y) != (p[k].y > y) &&
                x < p[j].x + (y - p[j].y) * (p[k].x - p[j].x) / (p[k].y - p[j].y))
                inside ^= 1;
        }
    }
    return inside;
}

static int priority_circulating(const PriorityShape* shape, const Entity* vehicle) {
    float x = vehicle->x, y = vehicle->y;
    if (!priority_on_ring(shape, x, y)) return 0;
    float nearest = INFINITY;
    int aligned = 0;
    for (int idx = shape->ring + 1; idx < shape->ring + shape->ring_points; idx++) {
        const PriorityPoint* end = &priority_rings[idx];
        const PriorityPoint* start = end - 1;
        float dx = end->x - start->x, dy = end->y - start->y, length2 = dx * dx + dy * dy;
        if (length2 == 0) continue;
        float fraction = fminf(1, fmaxf(0, ((x - start->x) * dx + (y - start->y) * dy) / length2));
        float offset_x = x - start->x - fraction * dx, offset_y = y - start->y - fraction * dy;
        float distance2 = offset_x * offset_x + offset_y * offset_y;
        if (distance2 < nearest) {
            nearest = distance2;
            float along = vehicle->heading_x * dx + vehicle->heading_y * dy;
            aligned = along > 0 && along * along >= .64f * length2;
        }
    }
    return aligned;
}

static int priority_gate_on_right(int gate, int other_gate) {
    if (gate < 0 || other_gate < 0) return 0;
    const PriorityGate* own = &priority_gates[gate];
    const PriorityGate* arm = &priority_gates[other_gate];
    return own->dx * arm->dy - own->dy * arm->dx > .342f &&
        own->dx * (arm->y - own->y) - own->dy * (arm->x - own->x) < 0;
}

static int priority_gates_opposing(int gate, int other_gate) {
    if (gate < 0 || other_gate < 0) return 0;
    const PriorityGate* own = &priority_gates[gate];
    const PriorityGate* other = &priority_gates[other_gate];
    const float cos_45 = .70710678f;
    if (own->dx * other->dx + own->dy * other->dy > -cos_45) return 0;
    float dx = other->x - own->x, dy = other->y - own->y;
    // Each entry must also face the opposite arm. Side-by-side lanes can have opposite headings.
    float forward = cos_45 * hypotf(dx, dy);
    return own->dx * dx + own->dy * dy > forward && other->dx * dx + other->dy * dy < -forward;
}

static int priority_gate_precedes(int role, int gate, int other_role, int other_gate, PriorityCheck check) {
    if (other_role == PRIORITY_SIGNAL) return 0;
    if (role == PRIORITY_YIELD && other_role == PRIORITY_MAIN) return 1;
    if (check == PRIORITY_EXIT_ORDER || role != other_role)
        return role == PRIORITY_RIGHT && priority_gate_on_right(gate, other_gate);
    // Equal-priority corridors include opposing traffic on left turns, even at right-hand-rule junctions.
    if (priority_gate_on_right(gate, other_gate)) return 1;
    // At a skewed junction the other driver can already owe ego priority from the right.
    return check == PRIORITY_LEFT_TURN_CORRIDOR && priority_gates_opposing(gate, other_gate) &&
        !priority_gate_on_right(other_gate, gate);
}

static int priority_position(float x, float y) {
    return isfinite(x) && isfinite(y) && fabsf(x) < 1.e6f && fabsf(y) < 1.e6f &&
        x != INVALID_POSITION && y != INVALID_POSITION;
}

static int priority_valid_replay_sample(const Entity* replay, int t) {
    return (!replay->traj_valid || replay->traj_valid[t]) &&
           priority_position(replay->traj_x[t], replay->traj_y[t]);
}

static int priority_valid_vehicle(const Entity* vehicle) {
    return vehicle->type == VEHICLE && vehicle->respawn_timestep == -1 && priority_position(vehicle->x, vehicle->y);
}

static PriorityVisit* priority_find_visit(PriorityAreaState* area, int actor) {
    for (int i = 0; i < area->count; i++)
        if (area->visits[i].actor == actor) return &area->visits[i];
    return NULL;
}

static PriorityVisit* priority_add_visit(PriorityAreaState* area) {
    if (area->count == area->capacity)
        area->visits = priority_grow(area->visits, &area->capacity, sizeof(*area->visits));
    return &area->visits[area->count++];
}

#include "priority_approach.h"
#include "priority_paths.h"
#include "priority_stop_line.h"

static void priority_apply_penalty(Drive* env, int actor, int slot, float scale, bool new_violation) {
    const Entity* vehicle = &env->entities[actor];
    float penalty = -vehicle->priority_violation_reward_coefficient * scale;
    env->rewards[slot] += penalty;
    record_reward_component(env, slot, REWARD_COMPONENT_PRIORITY_VIOLATION, penalty);
    if (new_violation) env->logs[slot].priority_violation_count += 1;
}

// Corridor overlaps and exit order share one penalty and one violation per visit.
static void priority_raise_visit_penalty(Drive* env, PriorityVisit* visit, float scale) {
    if (scale <= visit->charged_scale) return;
    priority_apply_penalty(env, visit->actor, visit->slot, scale - visit->charged_scale,
                           visit->charged_scale == 0.0f);
    visit->charged_scale = scale;
}

typedef struct { double length, width; } PriorityDimensions;

static inline PriorityDimensions priority_corridor_dimensions(const Entity* car, float max_width) {
    return (PriorityDimensions){fminf(car->length, PRIORITY_CORRIDOR_MAX_LENGTH), fminf(car->width, max_width)};
}

// Slide the other actor along the span. The boxes touch when their
// projections overlap on all four separating axes at the same travel distance.
static double priority_span_contact_distance(const Entity* ego, PriorityDimensions ego_size,
                                             PriorityDimensions other_size, const PrioritySpan* span) {
    double length = hypot(span->dx, span->dy);
    double hx = span->dx / length, hy = span->dy / length;
    double dx = ego->x - (span->x + span->first * span->dx);
    double dy = ego->y - (span->y + span->first * span->dy);
    double axes[4][2] = {{hx, hy}, {-hy, hx},
                         {ego->heading_x, ego->heading_y}, {-ego->heading_y, ego->heading_x}};
    double first = 0, last = (span->last - span->first) * length;
    for (int i = 0; i < 4; i++) {
        double ax = axes[i][0], ay = axes[i][1];
        double along = hx * ax + hy * ay;
        double offset = dx * ax + dy * ay;
        double extent = .5 * (other_size.length * fabs(along) + other_size.width * fabs(hx * ay - hy * ax)
            + ego_size.length * fabs(ego->heading_x * ax + ego->heading_y * ay)
            + ego_size.width * fabs(ego->heading_x * ay - ego->heading_y * ax));
        if (along == 0) {
            if (fabs(offset) > extent) return INFINITY;
            continue;
        }
        double a = (offset - extent) / along, b = (offset + extent) / along;
        first = fmax(first, fmin(a, b));
        last = fmin(last, fmax(a, b));
        if (first > last) return INFINITY;
    }
    return first;
}

// Compare arrival times at simulator precision at the five-second boundary.
static float priority_corridor_scale(float seconds) {
    return fminf(1.0f, fmaxf(0.0f, (PRIORITY_LOOKAHEAD_SECONDS - seconds) /
                                   (PRIORITY_LOOKAHEAD_SECONDS - PRIORITY_FULL_PENALTY_SECONDS)));
}

#include "priority_crosswalks.h"

static void init_priority_tracker(Drive* env) {
    PriorityTracker* tracker = calloc(1, sizeof(*tracker));
    if (!tracker) abort();
    for (int side = 0; side < 2; side++) tracker->debt_search[side].path.check = PRIORITY_EXIT_ORDER;
    memset(tracker->road_for_bar, -1, sizeof(tracker->road_for_bar));
    unsigned char complete_bar[PRIORITY_BARS] = {0};
    int matched = 0;
    for (int road = 0; road < env->num_roads; road++) {
        const StaticRoadEntity* line = &env->static_road_entities[road];
        if (line->type != STOP_SIGN && line->type != RIGHT_HAND_STOP_LINE && line->type != TRAFFIC_LIGHT_STOP_LINE) continue;
        int full = -1, partial = -1;
        for (int idx = 0; idx < (int)PRIORITY_BARS; idx++) {
            const PriorityBar* bar = &priority_bars[idx];
            int a = 0, b = 0;
            for (int point = 0; point < line->array_size; point++) {
                float x = line->traj_x[point], y = line->traj_y[point];
                a |= fabsf(x - bar->ax) < .05f && fabsf(y - bar->ay) < .05f;
                b |= fabsf(x - bar->bx) < .05f && fabsf(y - bar->by) < .05f;
            }
            if (!a && !b) continue;
            tracker->areas[bar->area].enabled = matched = 1;
            if (a && b) full = idx;
            else partial = partial == -1 ? idx : -2;
        }
        // Adjacent arms can share an endpoint. A cropped line identifies an
        // approach only if that endpoint is unique.
        int idx = full >= 0 ? full : partial;
        if (idx >= 0 && (full >= 0 || !complete_bar[idx])) tracker->road_for_bar[idx] = road;
        if (full >= 0) complete_bar[full] = 1;
    }
    if (matched && env->dynamic_map_generation)
        for (size_t idx = 0; idx < PRIORITY_AREAS; idx++) tracker->areas[idx].enabled = 1;
    tracker->has_junctions = matched;
    crosswalk_load_shapes(env, tracker);
    if (tracker->crosswalk_count && env->active_agent_count && env->dt > 0)
        crosswalk_init_pedestrians(env, tracker);
    if (matched || tracker->crosswalk_count) {
        env->priority_tracker = tracker;
        if (matched) tracker->fork_alternatives = priority_fork_alternatives(env->topology_graph);
        const char* overlay = getenv("SHOW_PRIORITY_RULES");
        if (env->num_objects && overlay && strcmp(overlay, "1") == 0) {
            tracker->corridor_blockers = calloc(env->num_objects, sizeof(*tracker->corridor_blockers));
            if (!tracker->corridor_blockers) abort();
        }
    } else free(tracker);
}

static void priority_observe_area(Drive* env, int slot, int idx, int seed) {
    int actor = env->active_agent_indices[slot];
    const Entity* vehicle = &env->entities[actor];
    const PriorityShape* shape = &priority_shapes[idx];
    PriorityAreaState* area = &env->priority_tracker->areas[idx];
    if (!area->enabled) return;
    int inside = priority_inside(shape, vehicle->x, vehicle->y);
    double enter = -1, leave = INFINITY;
    if (!seed && !priority_clip_segment_from(shape, vehicle->prev_x, vehicle->prev_y,
            vehicle->x, vehicle->y, 0, &enter, &leave) && !inside) return;
    if (!inside && (seed || leave <= fmax(0, enter))) {
        // A car that ended the last step on the boundary can leave at time zero.
        if (seed || leave != 0 || !priority_inside(shape, vehicle->prev_x, vehicle->prev_y)) return;
    }
    PriorityVisit* visit = priority_find_visit(area, actor);
    int on_ring = inside && shape->ring_points && priority_circulating(shape, vehicle);
    if (!visit) {
        seed = seed || priority_inside(shape, vehicle->prev_x, vehicle->prev_y);
        double at = seed ? -1 : fmax(0, enter);
        int gate = priority_gate(shape, vehicle, at, seed);
        if (gate < 0 && !(seed && on_ring)) return;
        visit = priority_add_visit(area);
        *visit = (PriorityVisit){.actor=actor, .slot=slot, .gate=gate, .entered=at,
            .role=gate < 0 ? PRIORITY_MAIN : priority_role(env, gate), .joined_ring=INT_MAX};
    }
    visit->exited = inside ? INFINITY : leave;
    visit->on_ring = on_ring;
    if (on_ring && visit->joined_ring == INT_MAX) visit->joined_ring = env->timestep;
}

static void priority_observe(Drive* env, int slot, int reset) {
    const Entity* car = &env->entities[env->active_agent_indices[slot]];
    int seed = reset || !priority_position(car->prev_x, car->prev_y);
    float x = seed ? car->x : car->prev_x, y = seed ? car->y : car->prev_y;
    int xmin = floorf(fminf(x, car->x)/32), xmax = floorf(fmaxf(x, car->x)/32);
    int ymin = floorf(fminf(y, car->y)/32), ymax = floorf(fmaxf(y, car->y)/32);
    // Include visits whose entry and exit both fall between two sampled poses.
    if ((int64_t)(xmax-xmin+1)*(ymax-ymin+1) > (int)PRIORITY_AREAS) {
        for (int idx = 0; idx < (int)PRIORITY_AREAS; idx++) priority_observe_area(env, slot, idx, seed);
        return;
    }
    for (int tx = xmin; tx <= xmax; tx++) for (int ty = ymin; ty <= ymax; ty++) {
        unsigned bucket = ((uint32_t)tx * 73856093u ^ (uint32_t)ty * 19349663u) & 4095u;
        for (int p = priority_offsets[bucket]; p < priority_offsets[bucket+1]; p++)
            priority_observe_area(env, slot, priority_candidates[p], seed);
    }
}

static double priority_lookahead_speed(const Entity* car) {
    double speed = hypot(car->vx, car->vy);
    return isfinite(speed) ? fmin(speed, PRIORITY_MAX_LOOKAHEAD_SPEED) : speed;
}

static double priority_lookahead_distance(const Entity* car) {
    double speed = priority_lookahead_speed(car);
    if (!isfinite(speed)) return 0;
    return fmax(PRIORITY_MIN_LOOKAHEAD_METERS, speed * PRIORITY_LOOKAHEAD_SECONDS);
}

// With a yielding entrant, report the closest gate and retain swept spans only
// for higher-priority approaches. The result is reused at the next projection.
static const PriorityPath* priority_project_path(Drive* env, const PriorityShape* shape,
        const Entity* car, double reach, const PriorityVisit* yielding, PriorityPathSearch* search) {
    if (!(reach > 0) || car->vx*car->heading_x + car->vy*car->heading_y < 0) return NULL;
    if (yielding && priority_inside(shape, car->x, car->y)) return NULL;
    int segment = -1;
    float fraction = 0;
    int road = trajectory_start_lane(env, car, &segment, &fraction, env->topology_graph);
    if (road < 0) return NULL;
    const StaticRoadEntity* lane = &env->static_road_entities[road];
    float dx = lane->traj_x[segment+1] - lane->traj_x[segment];
    float dy = lane->traj_y[segment+1] - lane->traj_y[segment];
    if (yielding && car->heading_x*dx + car->heading_y*dy < .9659258f * hypotf(dx, dy)) return NULL;

    priority_collect_lane_paths(env, shape, car, road, segment, fraction, reach, yielding, search);
    return &search->path;
}

static const PriorityPath* priority_project_vehicle_path(Drive* env, const PriorityShape* shape,
        const Entity* car, double reach, const PriorityVisit* yielding, PriorityCheck check) {
    PriorityPathSearch* search = &env->priority_tracker->path_search;
    search->path.check = check;
    return priority_project_path(env, shape, car, reach, yielding, search);
}

static const StaticRoadEntity* priority_current_lane(const Drive* env, const Entity* car) {
    int idx = car->current_lane_idx;
    if (idx < 0 || idx >= env->num_roads || env->static_road_entities[idx].type != ROAD_LANE) return NULL;
    return &env->static_road_entities[idx];
}

// The visualizer also uses geometric overlaps beyond a slow or stopped car's
// time horizon. Keep those separate from the predicted time of contact.
static int priority_blocks_path(Drive* env, const PriorityShape* shape, const PriorityVisit* yielding,
                                const Entity* other, const PriorityVisit* physical, double* seconds_to_contact) {
    const Entity* ego = &env->entities[yielding->actor];
    const StaticRoadEntity* ego_lane = priority_current_lane(env, ego);
    const StaticRoadEntity* other_lane = priority_current_lane(env, other);
    PriorityCheck check = ego_lane && ego_lane->turns_left && other_lane && !other_lane->turns_left
        ? PRIORITY_LEFT_TURN_CORRIDOR : PRIORITY_CORRIDOR;
    *seconds_to_contact = INFINITY;
    if (shape->ring_points) {
        if (!physical || !physical->on_ring || physical->joined_ring >= yielding->joined_ring) return 0;
    } else if (physical && !priority_gate_precedes(yielding->role, yielding->gate, physical->role,
                                                   physical->gate, check)) {
        return 0;
    }
    // The other vehicle projects the priority corridor. Ego must yield to it.
    PriorityDimensions ego_size = priority_corridor_dimensions(ego, PRIORITY_YIELD_CORRIDOR_MAX_WIDTH);
    PriorityDimensions other_size = priority_corridor_dimensions(other, PRIORITY_MAIN_CORRIDOR_MAX_WIDTH);
    double reach = priority_lookahead_distance(other);
    // The lane projection can be up to four metres from the current position.
    double radius = reach + 4 + .5*(hypot(ego_size.length, ego_size.width) + hypot(other_size.length, other_size.width));
    if (hypot(ego->x - other->x, ego->y - other->y) > radius) return 0;
    TTCPose a = {ego->x, ego->y, ego->heading_x, ego->heading_y};
    TTCPose b = {other->x, other->y, other->heading_x, other->heading_y};
    int touching = vehicle_boxes_overlap(&a, ego_size.length, ego_size.width, &b, other_size.length, other_size.width);
    if (physical && touching) {
        *seconds_to_contact = 0;
        return 1;
    }
    const PriorityPath* path = priority_project_vehicle_path(env, shape, other, reach, physical ? NULL : yielding, check);
    if (!path) return 0;
    double nearest = INFINITY;
    for (int i = 0; i < path->count; i++) {
        const PrioritySpan* span = &path->spans[i];
        double traveled = reach - span->remaining_at_first;
        if (traveled < nearest) {
            double contact = priority_span_contact_distance(ego, ego_size, other_size, span);
            nearest = fmin(nearest, traveled + contact);
        }
    }
    if (!isfinite(nearest)) return 0;
    double speed = priority_lookahead_speed(other);
    if (touching) *seconds_to_contact = 0;
    else if (speed > 0) *seconds_to_contact = nearest / speed;
    return 1;
}

static int priority_checks_corridor(const Drive* env, const PriorityShape* shape, const PriorityVisit* visit) {
    if (visit->role != PRIORITY_MAIN)
        return visit->role == PRIORITY_YIELD || visit->role == PRIORITY_RIGHT;
    if (shape->ring_points || visit->gate < 0) return 0;
    const StaticRoadEntity* lane = priority_current_lane(env, &env->entities[visit->actor]);
    PriorityCheck check = lane && lane->turns_left ? PRIORITY_LEFT_TURN_CORRIDOR : PRIORITY_CORRIDOR;
    int signed_yield = 0, main_has_priority = 0;
    for (int gate = shape->gate; gate < shape->gate + shape->gates; gate++) {
        int bar = priority_gates[gate].bar;
        if (bar < 0 || priority_bars[bar].role == PRIORITY_MAIN)
            main_has_priority |= priority_gate_precedes(PRIORITY_MAIN, visit->gate, PRIORITY_MAIN, gate, check);
        else if (priority_role(env, gate) == PRIORITY_YIELD)
            signed_yield = 1;
    }
    return signed_yield && main_has_priority;
}

static int priority_visible(const Entity* ego, const ActorObservationPartners* partners, int actor, int step) {
    for (int j = 0; j < partners->count; j++)
        if (partners->indices[j] == actor) return !observation_actor_is_hidden(ego, actor, step);
    return 0;
}

static PriorityOverlap* priority_find_overlap(PriorityAreaState* area, int debtor, int blocker) {
    for (int i = 0; i < area->overlap_count; i++) {
        PriorityOverlap* overlap = &area->overlaps[i];
        if (overlap->debtor == debtor && overlap->blocker == blocker) return overlap;
    }
    return NULL;
}

// Remember the first step of each continuous overlap, even for unseen cars.
// Leaving the corridor clears this decision before the next entry.
static const PriorityOverlap* priority_record_overlap(PriorityAreaState* area, int debtor, int blocker,
                                                      int step, bool visible) {
    PriorityOverlap* overlap = priority_find_overlap(area, debtor, blocker);
    if (!overlap) {
        if (area->overlap_count == area->overlap_capacity)
            area->overlaps = priority_grow(area->overlaps, &area->overlap_capacity, sizeof(*area->overlaps));
        overlap = &area->overlaps[area->overlap_count++];
        *overlap = (PriorityOverlap){.debtor=debtor, .blocker=blocker, .visible_at_entry=visible};
    }
    overlap->step = step;
    return overlap;
}

static void priority_check_overlaps(Drive* env, int idx, ActorObservationGrid* grid, double max_reach, int reset) {
    PriorityAreaState* area = &env->priority_tracker->areas[idx];
    unsigned char* blockers = env->priority_tracker->corridor_blockers;
    for (int i = 0; i < area->count; i++) {
        PriorityVisit* visit = &area->visits[i];
        if (isfinite(visit->exited)) continue;
        if (!priority_checks_corridor(env, &priority_shapes[idx], visit)) continue;
        if (visit->charged_scale >= 1.0f && !blockers) continue;
        const Entity* ego = &env->entities[visit->actor];
        int before_stop_line = -1;
        const ActorObservationPartners* partners = visible_observation_actors(env, grid, visit->slot);
        // Include corridors that reach ego from outside its observation radius.
        int candidates[MAX_AGENTS];
        PriorityDimensions size = priority_corridor_dimensions(ego, PRIORITY_YIELD_CORRIDOR_MAX_WIDTH);
        double radius = max_reach + 4 + .5*hypot(size.length, size.width);
        int count = nearby_actor_indices(env, grid, ego, radius, candidates);
        float max_scale = 0.0f;
        for (int j = 0; j < count; j++) {
            int actor = candidates[j];
            const Entity* other = &env->entities[actor];
            if (actor == visit->actor || !other->active_agent || !priority_valid_vehicle(other)) continue;
            if (fabs(other->x - ego->x) > radius || fabs(other->y - ego->y) > radius) continue;
            const PriorityVisit* physical = priority_find_visit(area, actor);
            if (physical && isfinite(physical->exited)) physical = NULL;
            double seconds;
            if (!priority_blocks_path(env, &priority_shapes[idx], visit, other, physical, &seconds)) continue;
            bool visible = priority_visible(ego, partners, actor, env->timestep);
            const PriorityOverlap* overlap = priority_record_overlap(area, visit->actor, actor, env->timestep, visible);
            // Waiting before the line suppresses penalties without restarting the overlap.
            if (reset || !visible) continue;
            if (before_stop_line < 0) before_stop_line = priority_before_stop_line(env, visit, ego);
            if (before_stop_line) continue;
            if (blockers) blockers[actor] = 1;
            if (!overlap->visible_at_entry) continue;
            // A stopped car's projected corridor has an infinite ETA until the bodies touch.
            float scale = isinf(seconds) ? PRIORITY_STOPPED_CORRIDOR_SCALE : priority_corridor_scale(seconds);
            max_scale = fmaxf(max_scale, scale);
            if (!blockers && max_scale == 1.0f) break;
        }
        if (!reset) priority_raise_visit_penalty(env, visit, max_scale);
    }
}

#include "priority_debts.h"

static void update_priority_tracker(Drive* env, int reset, ActorObservationGrid* grid) {
    PriorityTracker* tracker = env->priority_tracker;
    if (!tracker) return;
    if (tracker->corridor_blockers) memset(tracker->corridor_blockers, 0, env->num_objects);
    if (tracker->has_junctions) {
        if (reset) for (size_t i = 0; i < PRIORITY_AREAS; i++) {
            PriorityAreaState* area = &tracker->areas[i];
            for (int d = 0; d < area->debt_count; d++) priority_free_debt(&area->debts[d]);
            area->count = area->debt_count = area->overlap_count = 0;
        }
        double max_corridor_reach = 0;
        for (int slot = 0; slot < env->active_agent_count; slot++) {
            const Entity* car = &env->entities[env->active_agent_indices[slot]];
            if (!priority_valid_vehicle(car)) continue;
            priority_observe(env, slot, reset);
            double reach = priority_lookahead_distance(car);
            PriorityDimensions size = priority_corridor_dimensions(car, PRIORITY_MAIN_CORRIDOR_MAX_WIDTH);
            max_corridor_reach = fmax(max_corridor_reach, reach + .5*hypot(size.length, size.width));
        }
        for (size_t idx = 0; idx < PRIORITY_AREAS; idx++) {
            PriorityAreaState* area = &tracker->areas[idx];
            if (!area->count) continue;
            if (grid) priority_check_overlaps(env, idx, grid, max_corridor_reach, reset);
            if (!reset) {
                for (int i = 0; i < area->count; i++) {
                    PriorityVisit* ego = &area->visits[i];
                    if (ego->entered >= 0 && ego->charged_scale < 1.0f &&
                        (ego->role == PRIORITY_YIELD || ego->role == PRIORITY_RIGHT))
                        priority_accrue_debts(env, idx, ego, grid);
                }
                int kept = 0;
                for (int d = 0; d < area->debt_count; d++) {
                    if (priority_keep_debt(env, idx, &area->debts[d], grid)) area->debts[kept++] = area->debts[d];
                    else priority_free_debt(&area->debts[d]);
                }
                area->debt_count = kept;
            }
            int kept = 0;
            for (int i = 0; i < area->count; i++) {
                if (isfinite(area->visits[i].exited)) continue;
                area->visits[i].entered = area->visits[i].exited = -1;
                area->visits[kept++] = area->visits[i];
            }
            area->count = kept;
            kept = 0;
            for (int i = 0; i < area->overlap_count; i++) {
                PriorityOverlap* overlap = &area->overlaps[i];
                if (overlap->step == env->timestep && priority_find_visit(area, overlap->debtor))
                    area->overlaps[kept++] = *overlap;
            }
            area->overlap_count = kept;
        }
    }
    if (reset) {
        for (int i = 0; i < tracker->crosswalk_count; i++)
            if (tracker->crosswalks[i].charged_step)
                memset(tracker->crosswalks[i].charged_step, 0, env->active_agent_count * sizeof(int));
    } else {
        crosswalk_check_waiting_entries(env);
        crosswalk_check_corridors(env, grid);
    }
}

static void free_priority_tracker(Drive* env) {
    if (!env->priority_tracker) return;
    for (size_t idx = 0; idx < PRIORITY_AREAS; idx++) {
        PriorityAreaState* area = &env->priority_tracker->areas[idx];
        for (int d = 0; d < area->debt_count; d++) priority_free_debt(&area->debts[d]);
        free(area->visits);
        free(area->debts);
        free(area->overlaps);
    }
    free(env->priority_tracker->corridor_blockers);
    for (int i = 0; i < env->priority_tracker->crosswalk_count; i++) {
        free(env->priority_tracker->crosswalks[i].shape.crosswalk);
        free(env->priority_tracker->crosswalks[i].charged_step);
    }
    free(env->priority_tracker->crosswalks);
    free(env->priority_tracker->pedestrians);
    freeTopologyGraph(env->priority_tracker->fork_alternatives);
    priority_free_path_search(&env->priority_tracker->path_search);
    for (int side = 0; side < 2; side++) priority_free_path_search(&env->priority_tracker->debt_search[side]);
    free(env->priority_tracker);
    env->priority_tracker = NULL;
}
#endif
