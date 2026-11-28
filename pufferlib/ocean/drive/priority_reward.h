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
#define PRIORITY_REFRESH_SECONDS 0.5

enum { PRIORITY_PHYSICAL, PRIORITY_APPROACHING, PRIORITY_ARRIVING };
typedef struct {
    int actor, slot, gate, role;
    float entered, exited;
    int seen, offender_penalized;
    int approach;
    int forecast_gate; // Predicted gate before the physical entry tick.
    double eligible_after; // Forecast arrival time minus the five-second window.
    float route_distance;
} PriorityVisit;
typedef struct { int debtor, blocker; } PriorityDebt;
typedef struct {
    PriorityVisit* visits;
    PriorityDebt* debts;
    int count, capacity, debt_count, debt_capacity, enabled;
} PriorityAreaState;
typedef struct { int area, gate; float station; } PriorityLaneGate;
typedef struct { float* stations; int first_gate, gate_count; } PriorityLane;
// A span retains its original direction for collinear overlaps after clipping.
typedef struct { double x, y, dx, dy, first, last; int exits; } PrioritySpan;
typedef struct { PrioritySpan* spans; int count, capacity; } PriorityPath;
typedef struct { int road; double approach_left; } PriorityPathLane;
typedef struct {
    PriorityPath paths[2];
    PriorityPathLane* lanes;
    int count, capacity;
} PriorityPathSearch;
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
    PriorityLane* lanes;
    PriorityLaneGate* lane_gates;
    float* previous_reach;
    double next_refresh;
    Graph* fork_alternatives;
    PriorityPathSearch path_search;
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

static float priority_crossing(const PriorityShape* shape, const Entity* vehicle, int entering) {
    float lo = 0, hi = 1;
    for (int iter = 0; iter < 16; iter++) {
        float mid = (lo + hi) * .5f;
        float x = vehicle->prev_x + mid * (vehicle->x - vehicle->prev_x);
        float y = vehicle->prev_y + mid * (vehicle->y - vehicle->prev_y);
        int inside = priority_inside(shape, x, y);
        if (inside == entering) hi = mid; else lo = mid;
    }
    return hi;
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

static int priority_mapped_role(int gate) {
    int bar = priority_gates[gate].bar;
    return bar < 0 ? PRIORITY_MAIN : priority_bars[bar].role;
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

static int priority_circulating(const PriorityShape* shape, const Entity* vehicle, float at) {
    float x = vehicle->x, y = vehicle->y;
    if (at >= 0) {
        x = vehicle->prev_x + at * (x - vehicle->prev_x);
        y = vehicle->prev_y + at * (y - vehicle->prev_y);
    }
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
    if (role == PRIORITY_YIELD) return other_role == PRIORITY_MAIN;
    if (role != PRIORITY_RIGHT || gate < 0 || other_gate < 0) return 0;
    const PriorityGate* own = &priority_gates[gate];
    const PriorityGate* arm = &priority_gates[other_gate];
    return own->dx * arm->dy - own->dy * arm->dx > .342f &&
        own->dx * (arm->y - own->y) - own->dy * (arm->x - own->x) < 0;
}

static int priority_precedes(const Drive* env, const PriorityShape* shape, const PriorityVisit* ego, const PriorityVisit* other) {
    if (ego->actor == other->actor) return 0;
    if (ego->role == PRIORITY_YIELD && shape->ring_points)
        return priority_circulating(shape, &env->entities[other->actor], ego->entered);
    return priority_gate_precedes(ego->role, ego->gate, other->role, other->gate);
}

static int priority_position(float x, float y) {
    return isfinite(x) && isfinite(y) && fabsf(x) < 1.e6f && fabsf(y) < 1.e6f &&
        x != INVALID_POSITION && y != INVALID_POSITION;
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

// Keep a forecast debt after a route change only if the new gate also has
// priority over that particular entrant. A missing gate withdraws the forecast.
static void priority_recheck_forecast_debts(PriorityAreaState* area, int blocker, int gate, int role) {
    int kept = 0;
    for (int i = 0; i < area->debt_count; i++) {
        PriorityDebt debt = area->debts[i];
        if (debt.blocker == blocker) {
            if (gate < 0 || role == PRIORITY_SIGNAL) continue;
            const PriorityVisit* ego = priority_find_visit(area, debt.debtor);
            if (!priority_gate_precedes(ego->role, ego->gate, role, gate)) continue;
        }
        area->debts[kept++] = debt;
    }
    area->debt_count = kept;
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
        if (matched) priority_index_lane_gates(env);
    } else free(tracker);
}

static void priority_record_entry(PriorityAreaState* area, PriorityVisit* forecast, PriorityVisit physical) {
    if (forecast) {
        if (forecast->gate != physical.gate || forecast->role != physical.role)
            priority_recheck_forecast_debts(area, physical.actor, physical.gate, physical.role);
        if (physical.role != PRIORITY_SIGNAL) {
            physical.approach = PRIORITY_ARRIVING;
            physical.forecast_gate = forecast->gate;
            physical.eligible_after = forecast->eligible_after;
            physical.route_distance = forecast->route_distance;
        }
        *forecast = physical;
    } else *priority_add_visit(area) = physical;
}

static void priority_observe(Drive* env, int slot, int reset) {
    int actor = env->active_agent_indices[slot];
    const Entity* vehicle = &env->entities[actor];
    if (!priority_valid_vehicle(vehicle)) return;
    int tile_x = (int)floorf(vehicle->x / 32), tile_y = (int)floorf(vehicle->y / 32);
    unsigned bucket = ((uint32_t)tile_x * 73856093u ^ (uint32_t)tile_y * 19349663u) & 4095u;
    for (int pos = priority_offsets[bucket]; pos < priority_offsets[bucket + 1]; pos++) {
        int idx = priority_candidates[pos];
        const PriorityShape* shape = &priority_shapes[idx];
        PriorityAreaState* area = &env->priority_tracker->areas[idx];
        if (!area->enabled || !priority_inside(shape, vehicle->x, vehicle->y)) continue;
        PriorityVisit* visit = priority_find_visit(area, actor);
        if (visit && visit->approach != PRIORITY_APPROACHING) { visit->seen = 1; continue; }
        int seed = reset || !priority_position(vehicle->prev_x, vehicle->prev_y) ||
            priority_inside(shape, vehicle->prev_x, vehicle->prev_y);
        float at = seed ? -1 : priority_crossing(shape, vehicle, 1);
        int gate = priority_gate(shape, vehicle, at, seed);
        if (gate < 0 && !(seed && priority_circulating(shape, vehicle, -1))) {
            if (visit) {
                priority_recheck_forecast_debts(area, actor, -1, PRIORITY_SIGNAL);
                *visit = area->visits[--area->count];
            }
            continue;
        }
        int role = gate < 0 ? PRIORITY_MAIN : priority_role(env, gate);
        PriorityVisit physical = {.actor=actor, .slot=slot, .gate=gate, .role=role, .entered=at, .exited=2, .seen=1};
        priority_record_entry(area, visit, physical);
    }
}

static void priority_finish(Drive* env, int idx) {
    PriorityAreaState* area = &env->priority_tracker->areas[idx];
    for (int visit = 0; visit < area->count; visit++) {
        PriorityVisit* entry = &area->visits[visit];
        if (entry->seen) continue;
        const Entity* vehicle = &env->entities[entry->actor];
        if (entry->approach == PRIORITY_APPROACHING) {
            if (!priority_valid_vehicle(vehicle) || priority_role(env, entry->gate) == PRIORITY_SIGNAL) {
                entry->exited = -1;
                continue;
            }
            // A fast car can traverse the entire physical polygon in one tick.
            float at, exit_at;
            if (priority_position(vehicle->prev_x, vehicle->prev_y) &&
                priority_segment_entry(&priority_shapes[idx], vehicle->prev_x, vehicle->prev_y,
                                       vehicle->x, vehicle->y, &at, &exit_at)) {
                int gate = priority_gate(&priority_shapes[idx], vehicle, at, 0);
                if (gate < 0) { entry->exited = -1; continue; }
                PriorityVisit physical = {.actor=entry->actor, .slot=entry->slot, .gate=gate,
                    .role=priority_role(env, gate), .entered=at, .exited=exit_at};
                priority_record_entry(area, entry, physical);
            } else entry->seen = 1;
            continue;
        }
        entry->exited = vehicle->respawn_timestep != -1 || !priority_position(vehicle->x, vehicle->y)
            ? -1 : priority_crossing(&priority_shapes[idx], vehicle, 0);
    }
    for (int debtor = 0; debtor < area->count; debtor++) {
        const PriorityVisit* ego = &area->visits[debtor];
        if (ego->entered < 0 || (ego->role != PRIORITY_YIELD && ego->role != PRIORITY_RIGHT)) continue;
        double entry_time = ((double)env->timestep - 1 + ego->entered) * env->dt;
        for (int blocker = 0; blocker < area->count; blocker++) {
            const PriorityVisit* other = &area->visits[blocker];
            int forecast_in_time = other->approach != PRIORITY_PHYSICAL && other->eligible_after < entry_time;
            // Only the previously forecast arm could have had priority before physical entry.
            if (forecast_in_time && other->approach == PRIORITY_ARRIVING && other->forecast_gate != other->gate)
                forecast_in_time = priority_gate_precedes(ego->role, ego->gate,
                    priority_mapped_role(other->forecast_gate), other->forecast_gate);
            if ((!forecast_in_time && (other->approach == PRIORITY_APPROACHING || other->entered > ego->entered)) ||
                other->exited <= ego->entered ||
                !priority_precedes(env, &priority_shapes[idx], ego, other) ||
                !priority_paths_conflict(env, &priority_shapes[idx], ego, other, ego->entered)) continue;
            if (area->debt_count == area->debt_capacity)
                area->debts = priority_grow(area->debts, &area->debt_capacity, sizeof(*area->debts));
            area->debts[area->debt_count++] = (PriorityDebt){ego->actor, other->actor};
        }
    }
    int kept = 0;
    for (int idx_debt = 0; idx_debt < area->debt_count; idx_debt++) {
        PriorityDebt debt = area->debts[idx_debt];
        PriorityVisit *ego = NULL, *other = NULL;
        for (int visit = 0; visit < area->count; visit++) {
            if (area->visits[visit].actor == debt.debtor) ego = &area->visits[visit];
            if (area->visits[visit].actor == debt.blocker) other = &area->visits[visit];
        }
        assert(ego && other);
        if (ego->seen && !other->seen) continue;
        if (!ego->seen && (ego->offender_penalized || ego->exited < 0 || ego->exited >= other->exited)) continue;
        float at = ego->seen ? 1 : ego->exited;
        if (priority_shapes[idx].ring_points && ego->role == PRIORITY_YIELD &&
            !priority_circulating(&priority_shapes[idx], &env->entities[other->actor], at)) continue;
        if (!priority_paths_conflict(env, &priority_shapes[idx], ego, other, at)) continue;
        if (ego->seen) {
            area->debts[kept++] = debt;
        } else {
            priority_apply_penalty(env, ego->actor, ego->slot, 1.0f);
            ego->offender_penalized = 1;
        }
    }
    area->debt_count = kept;
    kept = 0;
    for (int visit = 0; visit < area->count; visit++) {
        if (!area->visits[visit].seen) continue;
        area->visits[visit].entered = -1;
        area->visits[visit].seen = 0;
        if (area->visits[visit].approach == PRIORITY_ARRIVING) area->visits[visit].approach = PRIORITY_PHYSICAL;
        area->visits[kept++] = area->visits[visit];
    }
    area->count = kept;
}

static void update_priority_tracker(Drive* env, int reset) {
    PriorityTracker* tracker = env->priority_tracker;
    if (!tracker) return;
    if (tracker->has_junctions) {
        if (reset) for (size_t idx = 0; idx < PRIORITY_AREAS; idx++)
            tracker->areas[idx].count = tracker->areas[idx].debt_count = 0;
        for (int slot = 0; slot < env->active_agent_count; slot++)
            priority_observe(env, slot, reset);
        for (int idx = 0; idx < (int)PRIORITY_AREAS; idx++)
            if (tracker->areas[idx].count) priority_finish(env, idx);
    }
    if (reset) tracker->crosswalk_debt_count = 0;
    else {
        crosswalk_check_waiting_entries(env);
        crosswalk_check_exits(env);
    }
    double now = (double)env->timestep * env->dt;
    if (!reset && now + 1e-7 < tracker->next_refresh) return;
    tracker->next_refresh = (floor((now + 1e-7) / PRIORITY_REFRESH_SECONDS) + 1) * PRIORITY_REFRESH_SECONDS;
    priority_refresh_approaches(env, reset);
    if (tracker->crosswalk_count && env->expert_static_car_count && env->dt > 0) crosswalk_refresh_debts(env);
}

static void free_priority_tracker(Drive* env) {
    if (!env->priority_tracker) return;
    for (size_t idx = 0; idx < PRIORITY_AREAS; idx++) {
        free(env->priority_tracker->areas[idx].visits);
        free(env->priority_tracker->areas[idx].debts);
    }
    if (env->priority_tracker->lanes)
        for (int i = 0; i < env->num_roads; i++) free(env->priority_tracker->lanes[i].stations);
    free(env->priority_tracker->lanes);
    free(env->priority_tracker->lane_gates);
    free(env->priority_tracker->previous_reach);
    for (int i = 0; i < env->priority_tracker->crosswalk_count; i++) {
        free(env->priority_tracker->crosswalks[i].shape.crosswalk);
        free(env->priority_tracker->crosswalks[i].visits);
    }
    free(env->priority_tracker->crosswalks);
    free(env->priority_tracker->crosswalk_debts);
    freeTopologyGraph(env->priority_tracker->fork_alternatives);
    priority_free_path_search(&env->priority_tracker->path_search);
    free(env->priority_tracker);
    env->priority_tracker = NULL;
}
#endif
