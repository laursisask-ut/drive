#ifndef DRIVE_PRIORITY_APPROACH_H
#define DRIVE_PRIORITY_APPROACH_H

// Keep the unclamped interval so callers can distinguish an inward crossing
// from a segment that starts inside. Sparse lanes can cross both boundaries.
static int priority_clip_segment_from(const PriorityShape* shape, double x, double y, double end_x, double end_y,
                                      double start, double* entry, double* exit_at) {
    if (shape->crosswalk) return crosswalk_clip(shape, x, y, end_x, end_y, start, entry, exit_at);
    if (fmax(x, end_x) < shape->xmin || fmin(x, end_x) > shape->xmax ||
        fmax(y, end_y) < shape->ymin || fmin(y, end_y) > shape->ymax) return 0;
    double enter = -INFINITY, leave = INFINITY;
    const PriorityPoint* p = priority_vertices + shape->vertex;
    for (int i = 0, j = shape->vertices-1; i < shape->vertices; j = i++) {
        double dx = p[i].x - p[j].x, dy = p[i].y - p[j].y;
        double side = dx * (y - p[j].y) - dy * (x - p[j].x);
        double change = dx * (end_y - y) - dy * (end_x - x);
        if (change < 0) enter = fmax(enter, -side / change);
        else if (change > 0) leave = fmin(leave, -side / change);
        else if (side > 0) return 0;
    }
    *entry = enter;
    *exit_at = leave;
    return fmin(leave, 1) >= fmax(enter, start);
}

static int priority_clip_segment(const PriorityShape* shape, double x, double y, double end_x, double end_y,
                                 double* entry, double* exit_at) {
    return priority_clip_segment_from(shape, x, y, end_x, end_y, 0, entry, exit_at);
}

static int priority_segment_entry(const PriorityShape* shape, float x, float y, float end_x, float end_y,
                                  float* entry, float* exit_at) {
    double enter, leave;
    if (!priority_clip_segment(shape, x, y, end_x, end_y, &enter, &leave) ||
        enter < -1e-6 || fmin(leave, 1) <= fmax(enter, 0)) return 0;
    *entry = (float)fmax(enter, 0);
    *exit_at = (float)fmin(leave, 1);
    return 1;
}

// Index actual inward crossings, so a parallel lane near a gate cannot acquire
// its priority. Gate stations and lane lengths are reused across forecast ticks.
static void priority_index_lane_gates(Drive* env) {
    PriorityTracker* tracker = env->priority_tracker;
    int sites[PRIORITY_AREAS], site_count = 0;
    unsigned char forecast_gate[sizeof(priority_gates) / sizeof(priority_gates[0])] = {0};
    for (int i = 0; i < (int)PRIORITY_AREAS; i++) {
        const PriorityShape* shape = &priority_shapes[i];
        if (!tracker->areas[i].enabled || shape->ring_points) continue;
        int end = shape->gate + shape->gates, has_forecast = 0;
        for (int gate = shape->gate; gate < end; gate++) {
            for (int entrant = shape->gate; entrant < end; entrant++) {
                if (priority_gate_precedes(priority_mapped_role(entrant), entrant, priority_mapped_role(gate), gate)) {
                    forecast_gate[gate] = 1;
                    has_forecast = 1;
                    break;
                }
            }
        }
        if (has_forecast) sites[site_count++] = i;
    }
    if (!site_count || env->active_agent_count < 2 || env->dt <= 0) return;
    tracker->lanes = calloc(env->num_roads, sizeof(*tracker->lanes));
    tracker->previous_reach = calloc(env->active_agent_count, sizeof(*tracker->previous_reach));
    if (!tracker->lanes || !tracker->previous_reach) abort();
    int count = 0, capacity = 0;
    for (int road = 0; road < env->num_roads; road++) {
        const StaticRoadEntity* lane = &env->static_road_entities[road];
        if (lane->type != ROAD_LANE || lane->array_size < 2) continue;
        PriorityLane* index = &tracker->lanes[road];
        index->stations = malloc(lane->array_size * sizeof(float));
        if (!index->stations) abort();
        index->first_gate = count;
        index->stations[0] = 0;
        const float *x = lane->traj_x, *y = lane->traj_y;
        float xmin = x[0], xmax = x[0], ymin = y[0], ymax = y[0];
        for (int j = 1; j < lane->array_size; j++) {
            index->stations[j] = index->stations[j-1] + hypotf(x[j]-x[j-1], y[j]-y[j-1]);
            xmin = fminf(xmin, x[j]); xmax = fmaxf(xmax, x[j]);
            ymin = fminf(ymin, y[j]); ymax = fmaxf(ymax, y[j]);
        }
        for (int s = 0; s < site_count; s++) {
            int area = sites[s];
            const PriorityShape* shape = &priority_shapes[area];
            if (xmax < shape->xmin || xmin > shape->xmax || ymax < shape->ymin || ymin > shape->ymax) continue;
            for (int j = 1; j < lane->array_size; j++) {
                float at, exit_at;
                if (!priority_segment_entry(shape, x[j-1], y[j-1], x[j], y[j], &at, &exit_at)) continue;
                float dx = x[j]-x[j-1], dy = y[j]-y[j-1], length = hypotf(dx, dy);
                int gate = priority_gate_at(shape, x[j-1] + at*dx, y[j-1] + at*dy, dx/length, dy/length, 0);
                if (gate < 0 || !forecast_gate[gate]) continue;
                if (count == capacity)
                    tracker->lane_gates = priority_grow(tracker->lane_gates, &capacity, sizeof(*tracker->lane_gates));
                tracker->lane_gates[count++] = (PriorityLaneGate){area, gate, index->stations[j-1] + at*length};
            }
        }
        index->gate_count = count - index->first_gate;
    }
}

static void priority_forecast_gate(Drive* env, int slot, const PriorityLaneGate* gate, float distance,
                                   float speed, double now, double horizon) {
    int actor = env->active_agent_indices[slot];
    PriorityAreaState* area = &env->priority_tracker->areas[gate->area];
    PriorityVisit* visit = priority_find_visit(area, actor);
    if (visit && (visit->approach != PRIORITY_APPROACHING ||
                  (visit->route_distance >= 0 && visit->route_distance <= distance))) return;
    int role = priority_role(env, gate->gate);
    if (role == PRIORITY_SIGNAL) return;
    int latched = visit && visit->gate == gate->gate && visit->eligible_after < now;
    if (!latched && (speed == 0 || distance > speed * horizon)) return;
    double eligible_after = latched ? visit->eligible_after : now + (double)distance / speed - PRIORITY_LOOKAHEAD_SECONDS;
    if (!visit) {
        const Entity* vehicle = &env->entities[actor];
        if (priority_inside(&priority_shapes[gate->area], vehicle->x, vehicle->y)) return;
        visit = priority_add_visit(area);
        *visit = (PriorityVisit){.actor=actor, .slot=slot, .entered=-1,
                                 .exited=2, .approach=PRIORITY_APPROACHING};
    } else if (visit->gate != gate->gate) {
        priority_recheck_forecast_debts(area, actor, eligible_after < now ? gate->gate : -1, role);
    }
    visit->gate = gate->gate;
    visit->role = role;
    visit->route_distance = distance;
    visit->eligible_after = eligible_after;
}

static void priority_predict_route(Drive* env, int slot, double now, double horizon, int reset) {
    PriorityTracker* tracker = env->priority_tracker;
    const Entity* car = &env->entities[env->active_agent_indices[slot]];
    if (!priority_valid_vehicle(car)) return;
    float speed = hypotf(car->vx, car->vy);
    float reach = fmaxf(speed * horizon, tracker->previous_reach[slot]);
    if (!isfinite(speed) || reach == 0 ||
        car->vx * car->heading_x + car->vy * car->heading_y < 0) return;
    int road = car->current_lane_idx, segment = -1;
    float fraction = 0;
    if (reset) {
        // Reset can precede the first physical lane-metric update.
        road = trajectory_start_lane(env, car, &segment, &fraction, NULL);
    } else if (road >= 0 && road < env->num_roads && tracker->lanes[road].stations) {
        float best = INFINITY;
        const StaticRoadEntity* lane = &env->static_road_entities[road];
        for (int j = 0; j+1 < lane->array_size; j++)
            ttc_lane_candidate(car, lane, j, road, &best, &road, &segment, &fraction, NULL);
        if (best > 4.0f) return;
    }
    if (segment < 0 || road < 0 || !tracker->lanes[road].stations) return;
    const StaticRoadEntity* lane = &env->static_road_entities[road];
    float dx = lane->traj_x[segment+1]-lane->traj_x[segment], dy = lane->traj_y[segment+1]-lane->traj_y[segment];
    if (car->heading_x*dx + car->heading_y*dy < 0.9659258f * hypotf(dx, dy)) return;
    const float* stations = tracker->lanes[road].stations;
    float lane_start = -(stations[segment] + fraction * (stations[segment+1] - stations[segment]));
    for (int hops = 0; hops < env->num_roads && lane_start <= reach; hops++) {
        const PriorityLane* index = &tracker->lanes[road];
        for (int i = index->first_gate; i < index->first_gate + index->gate_count; i++) {
            const PriorityLaneGate* gate = &tracker->lane_gates[i];
            float distance = lane_start + gate->station;
            if (distance >= 0 && distance <= reach)
                priority_forecast_gate(env, slot, gate, distance, speed, now, horizon);
        }
        int end = lane->array_size-1, next;
        lane_start += index->stations[end];
        if (lane_start > reach || !getNextLanes(env->topology_graph, road, &next, 1) ||
            next < 0 || next >= env->num_roads || !tracker->lanes[next].stations) break;
        const StaticRoadEntity* successor = &env->static_road_entities[next];
        lane_start += hypotf(successor->traj_x[0] - lane->traj_x[end], successor->traj_y[0] - lane->traj_y[end]);
        road = next;
        lane = successor;
    }
}

static void priority_refresh_approaches(Drive* env, int reset) {
    PriorityTracker* tracker = env->priority_tracker;
    if (!tracker->lane_gates) return;
    double now = (double)env->timestep * env->dt;
    memset(tracker->previous_reach, 0, env->active_agent_count * sizeof(float));
    for (size_t i = 0; i < PRIORITY_AREAS; i++) {
        PriorityAreaState* area = &tracker->areas[i];
        for (int j = 0; j < area->count; j++) {
            PriorityVisit* visit = &area->visits[j];
            if (visit->approach != PRIORITY_APPROACHING) continue;
            // Recheck the same route even if the approaching driver has braked.
            if (visit->eligible_after < now)
                tracker->previous_reach[visit->slot] = fmaxf(tracker->previous_reach[visit->slot], visit->route_distance + 4);
            visit->route_distance = -1;
        }
    }
    // Include the tick that reaches the next refresh, even when dt does not divide 0.5.
    double ticks = ceil((tracker->next_refresh - now - 1e-7) / env->dt);
    double horizon = PRIORITY_LOOKAHEAD_SECONDS + ticks * env->dt;
    for (int slot = 0; slot < env->active_agent_count; slot++)
        priority_predict_route(env, slot, now, horizon, reset);
    for (size_t i = 0; i < PRIORITY_AREAS; i++) {
        PriorityAreaState* area = &tracker->areas[i];
        int kept = 0;
        for (int j = 0; j < area->count; j++) {
            PriorityVisit* visit = &area->visits[j];
            if (visit->approach == PRIORITY_APPROACHING && visit->route_distance < 0)
                priority_recheck_forecast_debts(area, visit->actor, -1, PRIORITY_SIGNAL);
            else area->visits[kept++] = *visit;
        }
        area->count = kept;
    }
}
#endif
