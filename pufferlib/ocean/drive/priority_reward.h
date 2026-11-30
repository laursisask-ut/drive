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
#define PRIORITY_AREAS (sizeof(priority_shapes) / sizeof(priority_shapes[0]))
#define PRIORITY_BARS (sizeof(priority_bars) / sizeof(priority_bars[0]))
#define PRIORITY_LOOKAHEAD_SECONDS 5.0
#define PRIORITY_MIN_LOOKAHEAD_METERS 5.0
#define CROSSWALK_REFRESH_SECONDS 0.5

typedef struct {
    int actor, slot, gate, role;
    int penalized;
    double entered, exited; // Fractions of this step. A continuing visit entered before zero.
    int on_ring, joined_ring; // First circulating tick during this visit, or INT_MAX.
} PriorityVisit;
// A span retains its original direction for collinear overlaps after clipping.
typedef struct { double x, y, dx, dy, first, last; int exits; } PrioritySpan;
typedef struct {
    PrioritySpan* spans;
    int count, capacity;
    int entry_gate; // Closest reachable entry before filtering by priority.
    double remaining_at_entry;
    int through_junction; // For debt, the five-second budget applies only up to entry.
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
    PriorityVisit* visits;
    int count, capacity, enabled;
    PriorityDebt* debts;
    int debt_count, debt_capacity;
} PriorityAreaState;
typedef struct {
    int actor, valid_from, leaves;
    double entry, exit;
} CrosswalkReplayVisit;
typedef struct {
    PriorityShape shape;
    CrosswalkReplayVisit* visits;
    int count, capacity;
    int has_waiting_expert;
} PriorityCrosswalk;
typedef struct {
    int slot, area, blocker;
    double release;
} CrosswalkDebt;
typedef struct PriorityTracker {
    PriorityAreaState areas[PRIORITY_AREAS];
    int road_for_bar[PRIORITY_BARS];
    unsigned char* junction_blockers; // Current overlaps for the visualizer, indexed by actor.
    double next_refresh;
    Graph* fork_alternatives;
    PriorityPathSearch path_search;
    PriorityPathSearch debt_search[2];
    PriorityCrosswalk* crosswalks;
    int crosswalk_count;
    CrosswalkDebt* crosswalk_debts;
    int crosswalk_debt_count, crosswalk_debt_capacity;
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

static int priority_gate_precedes(int role, int gate, int other_role, int other_gate) {
    if (other_role == PRIORITY_SIGNAL) return 0;
    if (role == PRIORITY_YIELD) return other_role == PRIORITY_MAIN;
    if (role != PRIORITY_RIGHT || gate < 0 || other_gate < 0) return 0;
    const PriorityGate* own = &priority_gates[gate];
    const PriorityGate* arm = &priority_gates[other_gate];
    return own->dx * arm->dy - own->dy * arm->dx > .342f &&
        own->dx * (arm->y - own->y) - own->dy * (arm->x - own->x) < 0;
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

static void priority_apply_penalty(Drive* env, int actor, int slot, float scale) {
    const Entity* vehicle = &env->entities[actor];
    float penalty = -vehicle->priority_violation_reward_coefficient * scale;
    env->rewards[slot] += penalty;
    record_reward_component(env, slot, REWARD_COMPONENT_PRIORITY_VIOLATION, penalty);
    env->logs[slot].priority_violation_count += 1;
}

#include "priority_crosswalks.h"

static void init_priority_tracker(Drive* env) {
    PriorityTracker* tracker = calloc(1, sizeof(*tracker));
    if (!tracker) abort();
    for (int side = 0; side < 2; side++) tracker->debt_search[side].path.through_junction = 1;
    memset(tracker->road_for_bar, -1, sizeof(tracker->road_for_bar));
    int matched = 0;
    for (int road = 0; road < env->num_roads; road++) {
        const StaticRoadEntity* line = &env->static_road_entities[road];
        if (line->type != STOP_SIGN && line->type != RIGHT_HAND_STOP_LINE && line->type != TRAFFIC_LIGHT_STOP_LINE) continue;
        for (int point = 0; point < line->array_size; point++) {
            float x = line->traj_x[point], y = line->traj_y[point];
            for (int idx = 0; idx < (int)PRIORITY_BARS; idx++) {
                const PriorityBar* bar = &priority_bars[idx];
                if ((fabsf(x - bar->ax) < .05f && fabsf(y - bar->ay) < .05f) ||
                    (fabsf(x - bar->bx) < .05f && fabsf(y - bar->by) < .05f)) {
                    tracker->areas[bar->area].enabled = 1;
                    tracker->road_for_bar[idx] = road;
                    matched = 1;
                }
            }
        }
    }
    if (matched && env->dynamic_map_generation)
        for (size_t idx = 0; idx < PRIORITY_AREAS; idx++) tracker->areas[idx].enabled = 1;
    tracker->has_junctions = matched;
    crosswalk_load_shapes(env, tracker);
    int forecast_crosswalks = tracker->crosswalk_count && env->expert_static_car_count &&
                              env->active_agent_count && env->dt > 0;
    if (forecast_crosswalks) crosswalk_index_replays(env, tracker);
    if (matched || tracker->crosswalk_count) {
        env->priority_tracker = tracker;
        if (matched || forecast_crosswalks) tracker->fork_alternatives = priority_fork_alternatives(env->topology_graph);
        const char* overlay = getenv("SHOW_PRIORITY_RULES");
        if (matched && env->num_objects && overlay && strcmp(overlay, "1") == 0) {
            tracker->junction_blockers = calloc(env->num_objects, sizeof(*tracker->junction_blockers));
            if (!tracker->junction_blockers) abort();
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

static double priority_lookahead_distance(const Entity* car) {
    double speed = hypot(car->vx, car->vy);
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
        const Entity* car, double reach, const PriorityVisit* yielding) {
    return priority_project_path(env, shape, car, reach, yielding, &env->priority_tracker->path_search);
}

// A box at the center of a straight span, extended by the distance travelled,
// is the continuous sweep of the priority vehicle's body along that span.
static int priority_blocks_path(Drive* env, const PriorityShape* shape, const PriorityVisit* yielding,
                                const Entity* other, const PriorityVisit* physical) {
    const Entity* ego = &env->entities[yielding->actor];
    if (shape->ring_points) {
        if (!physical || !physical->on_ring || physical->joined_ring >= yielding->joined_ring) return 0;
    } else if (physical && !priority_gate_precedes(yielding->role, yielding->gate, physical->role, physical->gate)) {
        return 0;
    }
    if (physical && check_aabb_collision(ego, other)) return 1;
    double reach = priority_lookahead_distance(other);
    // The lane projection can be up to four metres from the current position.
    double radius = reach + 4 + .5*(hypot(ego->length, ego->width) + hypot(other->length, other->width));
    if (hypot(ego->x - other->x, ego->y - other->y) > radius) return 0;
    const PriorityPath* path = priority_project_vehicle_path(env, shape, other, reach, physical ? NULL : yielding);
    if (!path) return 0;
    TTCPose ego_pose = {ego->x, ego->y, ego->heading_x, ego->heading_y};
    for (int i = 0; i < path->count; i++) {
        const PrioritySpan* span = &path->spans[i];
        double length = hypot(span->dx, span->dy), mid = .5*(span->first + span->last);
        TTCPose sweep = {span->x + mid*span->dx, span->y + mid*span->dy, span->dx / length, span->dy / length};
        float swept_length = other->length + length*(span->last - span->first);
        if (vehicle_boxes_overlap(&ego_pose, ego->length, ego->width, &sweep, swept_length, other->width)) return 1;
    }
    return 0;
}

static void priority_check_overlaps(Drive* env, int idx, const ActorObservationGrid* grid, double max_reach) {
    PriorityAreaState* area = &env->priority_tracker->areas[idx];
    unsigned char* blockers = env->priority_tracker->junction_blockers;
    for (int i = 0; i < area->count; i++) {
        PriorityVisit* visit = &area->visits[i];
        if (isfinite(visit->exited)) continue;
        if (visit->role != PRIORITY_YIELD && visit->role != PRIORITY_RIGHT) continue;
        if (visit->penalized && !blockers) continue;
        const Entity* ego = &env->entities[visit->actor];
        float radius = max_reach + 4 + .5*hypot(ego->length, ego->width);
        int candidates[MAX_AGENTS];
        int count = nearby_actor_indices(env, grid, ego, radius, candidates);
        for (int j = 0; j < count; j++) {
            int actor = candidates[j];
            const Entity* other = &env->entities[actor];
            if (actor == visit->actor || !other->active_agent || !priority_valid_vehicle(other)) continue;
            const PriorityVisit* physical = priority_find_visit(area, actor);
            if (physical && isfinite(physical->exited)) physical = NULL;
            if (!priority_blocks_path(env, &priority_shapes[idx], visit, other, physical)) continue;
            if (!visit->penalized) {
                priority_apply_penalty(env, visit->actor, visit->slot, 1.0f);
                visit->penalized = 1;
            }
            if (!blockers) break;
            blockers[actor] = 1;
        }
    }
}

#include "priority_debts.h"

static void update_priority_tracker(Drive* env, int reset, const ActorObservationGrid* grid) {
    PriorityTracker* tracker = env->priority_tracker;
    if (!tracker) return;
    if (tracker->has_junctions) {
        if (reset) for (size_t i = 0; i < PRIORITY_AREAS; i++) {
            PriorityAreaState* area = &tracker->areas[i];
            for (int d = 0; d < area->debt_count; d++) priority_free_debt(&area->debts[d]);
            area->count = area->debt_count = 0;
        }
        if (tracker->junction_blockers) memset(tracker->junction_blockers, 0, env->num_objects);
        double max_reach = 0, max_approach = 0;
        for (int slot = 0; slot < env->active_agent_count; slot++) {
            const Entity* car = &env->entities[env->active_agent_indices[slot]];
            if (!priority_valid_vehicle(car)) continue;
            priority_observe(env, slot, reset);
            double reach = priority_lookahead_distance(car);
            max_reach = fmax(max_reach, reach + .5*hypot(car->length, car->width));
            if (!reset && priority_position(car->prev_x, car->prev_y)) {
                int prev = (car->ego_history_head + EGO_HISTORY_CAPACITY - 1) % EGO_HISTORY_CAPACITY;
                reach = fmax(reach, car->ego_history[prev][4] * PRIORITY_LOOKAHEAD_SECONDS);
                reach += hypot(car->x - car->prev_x, car->y - car->prev_y);
            }
            max_approach = fmax(max_approach, reach);
        }
        for (size_t idx = 0; idx < PRIORITY_AREAS; idx++) {
            PriorityAreaState* area = &tracker->areas[idx];
            if (!area->count) continue;
            if (!reset) {
                priority_check_overlaps(env, idx, grid, max_reach);
                for (int i = 0; i < area->count; i++) {
                    PriorityVisit* ego = &area->visits[i];
                    if (ego->entered >= 0 && !ego->penalized && (ego->role == PRIORITY_YIELD || ego->role == PRIORITY_RIGHT))
                        priority_accrue_debts(env, idx, ego, grid, max_approach);
                }
                int kept = 0;
                for (int d = 0; d < area->debt_count; d++) {
                    if (priority_keep_debt(env, idx, &area->debts[d])) area->debts[kept++] = area->debts[d];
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
        }
    }
    if (reset) tracker->crosswalk_debt_count = 0;
    else {
        crosswalk_check_waiting_entries(env);
        crosswalk_check_exits(env);
    }
    double now = (double)env->timestep * env->dt;
    if (!reset && now + 1e-7 < tracker->next_refresh) return;
    tracker->next_refresh = (floor((now + 1e-7) / CROSSWALK_REFRESH_SECONDS) + 1) * CROSSWALK_REFRESH_SECONDS;
    if (tracker->crosswalk_count && env->expert_static_car_count && env->dt > 0) crosswalk_refresh_debts(env);
}

static void free_priority_tracker(Drive* env) {
    if (!env->priority_tracker) return;
    for (size_t idx = 0; idx < PRIORITY_AREAS; idx++) {
        PriorityAreaState* area = &env->priority_tracker->areas[idx];
        for (int d = 0; d < area->debt_count; d++) priority_free_debt(&area->debts[d]);
        free(area->visits);
        free(area->debts);
    }
    free(env->priority_tracker->junction_blockers);
    for (int i = 0; i < env->priority_tracker->crosswalk_count; i++) {
        free(env->priority_tracker->crosswalks[i].shape.crosswalk);
        free(env->priority_tracker->crosswalks[i].visits);
    }
    free(env->priority_tracker->crosswalks);
    free(env->priority_tracker->crosswalk_debts);
    freeTopologyGraph(env->priority_tracker->fork_alternatives);
    priority_free_path_search(&env->priority_tracker->path_search);
    for (int side = 0; side < 2; side++) priority_free_path_search(&env->priority_tracker->debt_search[side]);
    free(env->priority_tracker);
    env->priority_tracker = NULL;
}
#endif
