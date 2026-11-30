#ifndef DRIVE_PRIORITY_CROSSWALKS_H
#define DRIVE_PRIORITY_CROSSWALKS_H

#define CROSSWALK_LOOKAHEAD_SECONDS 10.0f
#define CROSSWALK_WAITING_SPEED_LIMIT (5.0f / 3.6f) // m/s
#define CROSSWALK_WAITING_FULL_PENALTY_SPEED (30.0f / 3.6f) // m/s

// Crosswalks are sorted by xmin. Bound both replay and vehicle searches to
// their local part of the map, even when thousands of actors share a scenario.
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
            if (!area->has_waiting_expert && priority_inside(&area->shape, expert->x, expert->y)) {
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
                    priority_apply_penalty(env, actor, slot, penalty_scale);
                if (leave >= 1) break;
                start = nextafter(leave, INFINITY);
            }
        }
    }
}

static void crosswalk_index_visit(PriorityCrosswalk* area, int actor, const Entity* replay, int begin, int end) {
    for (int t = begin; t < end; t++) {
        double start = 0, enter, leave;
        while (crosswalk_clip(&area->shape, replay->traj_x[t], replay->traj_y[t],
                              replay->traj_x[t+1], replay->traj_y[t+1], start, &enter, &leave)) {
            double entry = t + fmax(0, enter), exit_at = t + fmin(1, leave);
            if (exit_at > entry) {
                CrosswalkReplayVisit* visit = area->count ? &area->visits[area->count-1] : NULL;
                if (!visit || visit->actor != actor || visit->exit != entry) {
                    if (area->count == area->capacity)
                        area->visits = priority_grow(area->visits, &area->capacity, sizeof(*area->visits));
                    visit = &area->visits[area->count++];
                    *visit = (CrosswalkReplayVisit){.actor=actor, .valid_from=begin, .entry=entry};
                }
                visit->exit = exit_at;
                visit->leaves = leave <= 1;
            }
            if (leave >= 1) break;
            start = nextafter(leave, INFINITY);
        }
    }
}

// Replay poses are immutable across resets. Index each continuous valid visit
// once, including its sub-tick exit. Invalid gaps never become crossing paths.
static void crosswalk_index_replays(const Drive* env, PriorityTracker* tracker) {
    if (!tracker->crosswalk_count) return;
    for (int n = 0; n < env->expert_static_car_count; n++) {
        int actor = env->expert_static_car_indices[n];
        const Entity* replay = &env->entities[actor];
        if (replay->active_agent || !replay->traj_x || !replay->traj_y) continue;
        for (int begin = 0; begin < replay->array_size;) {
            if (!priority_valid_replay_sample(replay, begin)) { begin++; continue; }
            int end = begin;
            float xmin = replay->traj_x[begin], xmax = xmin, ymin = replay->traj_y[begin], ymax = ymin;
            while (end + 1 < replay->array_size && priority_valid_replay_sample(replay, end+1)) {
                end++;
                xmin = fminf(xmin, replay->traj_x[end]); xmax = fmaxf(xmax, replay->traj_x[end]);
                ymin = fminf(ymin, replay->traj_y[end]); ymax = fmaxf(ymax, replay->traj_y[end]);
            }
            if (xmin != xmax || ymin != ymax) {
                for (int i = crosswalk_first_candidate(tracker, xmin); i < tracker->crosswalk_count; i++) {
                    PriorityCrosswalk* area = &tracker->crosswalks[i];
                    if (area->shape.xmin > xmax) break;
                    if (area->shape.xmax >= xmin && area->shape.ymin <= ymax && area->shape.ymax >= ymin)
                        crosswalk_index_visit(area, actor, replay, begin, end);
                }
            }
            begin = end+1;
        }
    }
}

static int crosswalk_path_conflict(const PriorityPath* path, const Entity* replay, double first, double last,
                                   const CrosswalkReplayVisit* visit, float ego_width) {
    for (int t = (int)first; t < last; t++) {
        double x = replay->traj_x[t], y = replay->traj_y[t];
        double dx = replay->traj_x[t+1]-x, dy = replay->traj_y[t+1]-y;
        if (dx == 0 && dy == 0) continue;
        PrioritySpan segment = {x, y, dx, dy, fmax(0, first-t), fmin(1, last-t),
                                visit->leaves && last == visit->exit && t+1 >= last};
        for (int i = 0; i < path->count; i++)
            if (priority_spans_intersect(&path->spans[i], &segment) ||
                priority_shared_exit(&path->spans[i], &segment, .5*(ego_width + replay->width))) return 1;
    }
    return 0;
}

static void crosswalk_refresh_debts(Drive* env) {
    PriorityTracker* tracker = env->priority_tracker;
    tracker->crosswalk_debt_count = 0;
    double now = env->timestep, until = now + CROSSWALK_LOOKAHEAD_SECONDS / env->dt;
    PriorityPathSearch* search = &tracker->path_search;
    PriorityPath* path = &search->path;
    for (int slot = 0; slot < env->active_agent_count; slot++) {
        const Entity* car = &env->entities[env->active_agent_indices[slot]];
        if (!priority_valid_vehicle(car)) continue;
        double reach = hypot(car->vx, car->vy) * CROSSWALK_LOOKAHEAD_SECONDS;
        if (!isfinite(reach)) continue;
        // trajectory_start_lane permits up to 4 m lateral distance to a lane.
        double radius = reach + 4;
        int road = -1, segment = -1, projected = 0;
        float fraction = 0;
        for (int i = crosswalk_first_candidate(tracker, car->x-radius); i < tracker->crosswalk_count; i++) {
            const PriorityCrosswalk* area = &tracker->crosswalks[i];
            const PriorityShape* shape = &area->shape;
            if (shape->xmin > car->x+radius) break;
            if (!area->count || shape->xmax < car->x-radius || shape->ymin > car->y+radius ||
                shape->ymax < car->y-radius) continue;
            int traced = 0, owing_to = -1;
            for (int j = 0; j < area->count; j++) {
                const CrosswalkReplayVisit* visit = &area->visits[j];
                double first = fmax(now, visit->entry), last = fmin(until, visit->exit);
                if (visit->valid_from > now || first >= last || visit->actor == owing_to) continue;
                if (!projected) {
                    road = trajectory_start_lane(env, car, &segment, &fraction, env->topology_graph);
                    projected = 1;
                }
                if (road < 0) break;
                if (!traced) {
                    priority_collect_lane_paths(env, shape, car, road, segment, fraction, reach, NULL, search);
                    traced = 1;
                }
                if (!path->count) break;
                if (!crosswalk_path_conflict(path, &env->entities[visit->actor], first, last, visit, car->width))
                    continue;
                // A later visit by this same expert starts a new obligation.
                owing_to = visit->actor;
                if (tracker->crosswalk_debt_count == tracker->crosswalk_debt_capacity)
                    tracker->crosswalk_debts = priority_grow(tracker->crosswalk_debts, &tracker->crosswalk_debt_capacity,
                                                             sizeof(*tracker->crosswalk_debts));
                tracker->crosswalk_debts[tracker->crosswalk_debt_count++] =
                    (CrosswalkDebt){slot, i, visit->actor, visit->exit};
            }
        }
    }
}

static void crosswalk_check_exits(Drive* env) {
    PriorityTracker* tracker = env->priority_tracker;
    int kept = 0;
    for (int i = 0; i < tracker->crosswalk_debt_count;) {
        CrosswalkDebt debt = tracker->crosswalk_debts[i];
        int end = i+1;
        while (end < tracker->crosswalk_debt_count && tracker->crosswalk_debts[end].slot == debt.slot &&
               tracker->crosswalk_debts[end].area == debt.area) end++;
        int actor = env->active_agent_indices[debt.slot];
        const Entity* car = &env->entities[actor];
        if (!priority_valid_vehicle(car) || !priority_position(car->prev_x, car->prev_y)) { i = end; continue; }
        const PriorityShape* shape = &tracker->crosswalks[debt.area].shape;
        double enter, leave;
        if (crosswalk_clip(shape, car->prev_x, car->prev_y, car->x, car->y, 0, &enter, &leave) &&
            leave < 1 && leave >= 0 && leave > enter) {
            for (; i < end; i++) {
                if (env->timestep - 1 + leave < tracker->crosswalk_debts[i].release - 1e-7) {
                    priority_apply_penalty(env, actor, debt.slot, 1.0f);
                    break;
                }
            }
            i = end;
        } else for (; i < end; i++) {
            if (tracker->crosswalk_debts[i].release > env->timestep)
                tracker->crosswalk_debts[kept++] = tracker->crosswalk_debts[i];
        }
    }
    tracker->crosswalk_debt_count = kept;
}

#endif
