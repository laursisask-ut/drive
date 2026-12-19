#ifndef DRIVE_PRIORITY_CROSSWALKS_H
#define DRIVE_PRIORITY_CROSSWALKS_H

#define CROSSWALK_SIDE_CLEARANCE 0.5
#define CROSSWALK_WAITING_SPEED_LIMIT (5.0f / 3.6f) // m/s
#define CROSSWALK_WAITING_FULL_PENALTY_SPEED (30.0f / 3.6f) // m/s

static int crosswalk_light_color(const Drive* env, const PriorityCrosswalk* area) {
    const TrafficLightController* controller = area->controller;
    if (!env->traffic_lights_enabled || !controller) return TRAFFIC_LIGHT_OFF;
    const TrafficLightPlan* plan = controller->plan;
    if (controller->scripted) {
        if (!controller->scripted_active) return TRAFFIC_LIGHT_OFF;
        unsigned straight = plan->crosswalks[area->column].straight;
        return (controller->scripted_green & straight) ? TRAFFIC_LIGHT_RED : TRAFFIC_LIGHT_GREEN;
    }
    // Pedestrians keep the current indication through vehicle yellow.
    return plan->phases[controller->phase].crosswalks[area->column] == 'R' ? TRAFFIC_LIGHT_RED : TRAFFIC_LIGHT_GREEN;
}

// Crosswalks are sorted by xmin. Start with the first potentially overlapping crossing.
static int crosswalk_first_candidate(const PriorityTracker* tracker, double xmin) {
    int lo = 0, hi = tracker->crosswalk_count;
    double left = xmin - tracker->max_crosswalk_width;
    while (lo < hi) {
        int mid = lo + (hi-lo)/2;
        if (tracker->crosswalks[mid].shape.xmin < left) lo = mid+1;
        else hi = mid;
    }
    return lo;
}

static int crosswalk_mark_waiting_experts(const Drive* env) {
    PriorityTracker* tracker = env->priority_tracker;
    for (int i = 0; i < tracker->crosswalk_count; i++) tracker->crosswalks[i].has_waiting_expert = 0;

    // Use motion over this step so a replay can wait, depart and wait again.
    int any_waiting = 0, t = env->timestep;
    for (int n = 0; n < env->static_car_count; n++) {
        const Entity* expert = &env->entities[env->static_car_indices[n]];
        if (!expert->mark_as_expert || expert->active_agent || expert->x != expert->prev_x ||
            expert->y != expert->prev_y || !priority_position(expert->x, expert->y)) continue;
        // Generated single-pose actors stay in place after their last sample.
        if (!env->dynamic_map_generation && (t < 1 || t >= expert->array_size ||
            (expert->traj_valid && (!expert->traj_valid[t-1] || !expert->traj_valid[t])))) continue;
        for (int i = crosswalk_first_candidate(tracker, expert->x); i < tracker->crosswalk_count; i++) {
            PriorityCrosswalk* area = &tracker->crosswalks[i];
            if (area->shape.xmin > expert->x) break;
            if (!area->has_waiting_expert && priority_inside(&area->shape, expert->x, expert->y) &&
                crosswalk_light_color(env, area) != TRAFFIC_LIGHT_RED) {
                area->has_waiting_expert = 1;
                any_waiting = 1;
            }
        }
    }
    return any_waiting;
}

static void crosswalk_check_waiting_entries(Drive* env) {
    const PriorityTracker* tracker = env->priority_tracker;
    if (!tracker->crosswalk_count || !env->static_car_count || !crosswalk_mark_waiting_experts(env)) return;
    for (int slot = 0; slot < env->active_agent_count; slot++) {
        int actor = env->active_agent_indices[slot];
        const Entity* car = &env->entities[actor];
        if (!priority_valid_vehicle(car) || !priority_position(car->prev_x, car->prev_y)) continue;
        float speed = hypotf(car->vx, car->vy);
        if (!(speed > CROSSWALK_WAITING_SPEED_LIMIT)) continue;
        float penalty_scale = fminf(1.0f, (speed - CROSSWALK_WAITING_SPEED_LIMIT) /
            (CROSSWALK_WAITING_FULL_PENALTY_SPEED - CROSSWALK_WAITING_SPEED_LIMIT));
        // Use the heading at each end of the step so steering moves the front bumper too.
        int prev = (car->ego_history_head + EGO_HISTORY_CAPACITY - 1) % EGO_HISTORY_CAPACITY;
        const float* prev_pose = car->ego_history[prev];
        float half_length = .5f * car->length;
        float prev_front_x = car->prev_x + half_length * prev_pose[2];
        float prev_front_y = car->prev_y + half_length * prev_pose[3];
        float front_x = car->x + half_length * car->heading_x;
        float front_y = car->y + half_length * car->heading_y;
        float xmin = fminf(prev_front_x, front_x), xmax = fmaxf(prev_front_x, front_x);
        for (int i = crosswalk_first_candidate(tracker, xmin); i < tracker->crosswalk_count; i++) {
            const PriorityCrosswalk* area = &tracker->crosswalks[i];
            if (area->shape.xmin > xmax) break;
            if (!area->has_waiting_expert) continue;
            double start = 0, enter, leave;
            while (crosswalk_clip(&area->shape, prev_front_x, prev_front_y, front_x, front_y, start, &enter, &leave)) {
                if (enter > 0 && leave > enter && (start > 0 || !priority_inside(&area->shape, prev_front_x, prev_front_y)))
                    priority_apply_penalty(env, actor, slot, penalty_scale, true);
                if (leave >= 1) break;
                start = nextafter(leave, INFINITY);
            }
        }
    }
}

// Generated maps encode pedestrians and scooter riders as vehicle-type
// experts. Their dimensions come from the two pedestrian profiles in mapgen.py.
static int crosswalk_is_pedestrian(const Entity* actor) {
    if (actor->type == PEDESTRIAN) return 1;
    if (actor->type != VEHICLE || !actor->mark_as_expert) return 0;
    return (actor->width >= .36f && actor->width <= .6f && actor->length >= .2f && actor->length <= .6f &&
            actor->height >= 1.4f && actor->height <= 2.2f) ||
           (actor->width >= .5f && actor->width <= .7f && actor->length >= 1.2f && actor->length <= 1.6f &&
            actor->height >= 1.7f && actor->height <= 2.3f);
}

static void crosswalk_init_pedestrians(const Drive* env, PriorityTracker* tracker) {
    for (int i = 0; i < env->active_agent_count + env->expert_static_car_count; i++) {
        int id = i < env->active_agent_count ? env->active_agent_indices[i] :
            env->expert_static_car_indices[i - env->active_agent_count];
        const Entity* ped = &env->entities[id];
        if (!crosswalk_is_pedestrian(ped)) continue;
        double reach = 0;
        if (!ped->active_agent) {
            if (!ped->traj_x || !ped->traj_y) continue;
            // Bound travel even if the replay accelerates or turns during the forecast.
            double max_step2 = 0;
            for (int t = 1; t < ped->array_size; t++) {
                if (!priority_valid_replay_sample(ped, t-1) || !priority_valid_replay_sample(ped, t)) continue;
                double dx = ped->traj_x[t] - ped->traj_x[t-1], dy = ped->traj_y[t] - ped->traj_y[t-1];
                max_step2 = fmax(max_step2, dx*dx + dy*dy);
            }
            if (!max_step2) continue;
            reach = sqrt(max_step2) * PRIORITY_LOOKAHEAD_SECONDS / env->dt;
        }
        if (!tracker->pedestrians) {
            tracker->pedestrians = calloc(env->num_objects, sizeof(*tracker->pedestrians));
            if (!tracker->pedestrians) abort();
        }
        double radius = .5 * hypot(ped->length, ped->width + 2 * CROSSWALK_SIDE_CLEARANCE);
        tracker->pedestrians[id] = (CrosswalkPedestrian){.radius=radius, .replay_reach=reach};
        tracker->max_pedestrian_radius = fmax(tracker->max_pedestrian_radius, radius);
    }
}

// First contact as a fraction of this motion segment. Clip the pedestrian's
// path to each connected part of the mapped crossing, including its 1 m buffer.
static double crosswalk_segment_contact(const PriorityShape* shape, const Entity* car, const Entity* ped,
        double x, double y, double ex, double ey, double limit, double radius) {
    if (fmax(x,ex) < car->x-radius || fmin(x,ex) > car->x+radius ||
        fmax(y,ey) < car->y-radius || fmin(y,ey) > car->y+radius || (x == ex && y == ey)) return INFINITY;
    PrioritySpan span = {.x=x, .y=y, .dx=ex-x, .dy=ey-y};
    PriorityDimensions car_size = {car->length, car->width};
    PriorityDimensions ped_size = {ped->length, ped->width + 2 * CROSSWALK_SIDE_CLEARANCE};
    double start = 0, enter, leave;
    while (crosswalk_clip(shape, x, y, ex, ey, start, &enter, &leave)) {
        span.first = fmax(start, enter);
        span.last = fmin(limit, leave);
        if (span.first > span.last) break;
        double distance = priority_span_contact_distance(car, car_size, ped_size, &span);
        if (isfinite(distance)) return span.first + distance / hypot(span.dx, span.dy);
        if (leave >= limit) break;
        start = nextafter(leave, INFINITY);
    }
    return INFINITY;
}

static double crosswalk_contact_seconds(const Drive* env, const PriorityShape* shape, const Entity* car,
                                        const Entity* ped, CrosswalkPedestrian forecast, double car_radius) {
    const int now = env->timestep;
    if (!ped->active_agent && (now >= ped->array_size || !priority_valid_replay_sample(ped, now))) return INFINITY;
    double reach = ped->active_agent ? hypot(ped->vx, ped->vy) * PRIORITY_LOOKAHEAD_SECONDS : forecast.replay_reach;
    double radius = car_radius + forecast.radius;
    if (hypot(ped->x - car->x, ped->y - car->y) > reach + radius) return INFINITY;
    TTCPose ego = {car->x, car->y, car->heading_x, car->heading_y};
    TTCPose body = {ped->x, ped->y, ped->heading_x, ped->heading_y};
    if (priority_inside(shape, ped->x, ped->y) && vehicle_boxes_overlap(&ego, car->length, car->width,
            &body, ped->length, ped->width + 2 * CROSSWALK_SIDE_CLEARANCE)) return 0;
    if (ped->active_agent) {
        double fraction = crosswalk_segment_contact(shape, car, ped, ped->x, ped->y,
            ped->x + ped->vx * PRIORITY_LOOKAHEAD_SECONDS, ped->y + ped->vy * PRIORITY_LOOKAHEAD_SECONDS, 1, radius);
        return fraction * PRIORITY_LOOKAHEAD_SECONDS;
    }
    double until = fmin(now + PRIORITY_LOOKAHEAD_SECONDS / env->dt, ped->array_size - 1);
    for (int t = now; t < until; t++) {
        if (!priority_valid_replay_sample(ped, t+1)) break;
        double at = crosswalk_segment_contact(shape, car, ped, ped->traj_x[t], ped->traj_y[t],
            ped->traj_x[t+1], ped->traj_y[t+1], fmin(1, until-t), radius);
        if (isfinite(at)) return (t - now + at) * env->dt;
    }
    return INFINITY;
}

static int crosswalk_pedestrian_is_moving(const Entity* ped) {
    // A replay appearing after a gap has no previous position to compare.
    if (!priority_position(ped->prev_x, ped->prev_y)) return ped->vx != 0 || ped->vy != 0;
    return ped->x != ped->prev_x || ped->y != ped->prev_y;
}

static void crosswalk_check_corridors(Drive* env, ActorObservationGrid* grid) {
    PriorityTracker* tracker = env->priority_tracker;
    if (!tracker->pedestrians) return;
    for (int slot = 0; slot < env->active_agent_count; slot++) {
        int actor = env->active_agent_indices[slot];
        const Entity* car = &env->entities[actor];
        if (!priority_valid_vehicle(car) || tracker->pedestrians[actor].radius) continue;
        double car_radius = .5 * hypot(car->length, car->width);
        double radius = car_radius + tracker->max_pedestrian_radius;
        for (int i = crosswalk_first_candidate(tracker, car->x-radius); i < tracker->crosswalk_count; i++) {
            PriorityCrosswalk* area = &tracker->crosswalks[i];
            const PriorityShape* shape = &area->shape;
            if (shape->xmin > car->x+radius) break;
            if (shape->xmax < car->x-radius || shape->ymax < car->y-radius || shape->ymin > car->y+radius) continue;
            int charged = area->charged_step && area->charged_step[slot] > 0 && area->charged_step[slot] >= env->timestep;
            if (charged && crosswalk_touches_car(shape, car)) {
                area->charged_step[slot] = env->timestep + 1;
                if (!tracker->corridor_blockers) continue;
            }
            if (crosswalk_light_color(env, area) == TRAFFIC_LIGHT_RED) continue;
            const ActorObservationPartners* partners = visible_observation_actors(env, grid, slot);
            float scale = 0;
            for (int j = 0; j < partners->count; j++) {
                int id = partners->indices[j];
                const Entity* ped = &env->entities[id];
                CrosswalkPedestrian forecast = tracker->pedestrians[id];
                if (!forecast.radius || !crosswalk_pedestrian_is_moving(ped) ||
                    observation_actor_is_hidden(car, id, env->timestep)) continue;
                double seconds = crosswalk_contact_seconds(env, shape, car, ped, forecast, car_radius);
                if (seconds >= PRIORITY_LOOKAHEAD_SECONDS) continue;
                if (tracker->corridor_blockers) tracker->corridor_blockers[id] = 1;
                scale = fmaxf(scale, priority_corridor_scale(seconds));
                if (scale == 1 && !tracker->corridor_blockers) break;
            }
            if (scale <= 0) continue;
            if (!charged) priority_apply_penalty(env, actor, slot, scale, true);
            if (!area->charged_step) {
                area->charged_step = calloc(env->active_agent_count, sizeof(*area->charged_step));
                if (!area->charged_step) abort();
            }
            area->charged_step[slot] = env->timestep + 1;
        }
    }
}

#endif
