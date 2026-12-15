#ifndef DRIVE_PRIORITY_DEBTS_H
#define DRIVE_PRIORITY_DEBTS_H

// Sample both participants at the same instant, including steps in which both
// cross a boundary. The dynamics history holds the pre-action heading and speed.
static Entity priority_pose_at(const Entity* car, double at) {
    Entity pose = {.x=car->x, .y=car->y, .heading_x=car->heading_x, .heading_y=car->heading_y,
                   .vx=car->vx, .vy=car->vy, .width=car->width};
    if (at == 1 || !priority_position(car->prev_x, car->prev_y)) return pose;
    pose.x = car->prev_x + at * (car->x - car->prev_x);
    pose.y = car->prev_y + at * (car->y - car->prev_y);
    int prev = (car->ego_history_head + EGO_HISTORY_CAPACITY - 1) % EGO_HISTORY_CAPACITY;
    const float* h = car->ego_history[prev];
    if (h[0] == car->prev_x && h[1] == car->prev_y && (h[2] || h[3])) {
        float hx = h[2] + at*(pose.heading_x - h[2]), hy = h[3] + at*(pose.heading_y - h[3]);
        float norm = hypotf(hx, hy);
        if (norm > 0) { pose.heading_x = hx/norm; pose.heading_y = hy/norm; }
        float speed = h[4] + at*(hypot(car->vx, car->vy) - h[4]);
        if (car->vx*car->heading_x + car->vy*car->heading_y < 0) speed = -speed;
        pose.vx = speed*pose.heading_x;
        pose.vy = speed*pose.heading_y;
    }
    return pose;
}

static int priority_routes_conflict(const PriorityPath* a, const PriorityPath* b, double half_widths) {
    if (!a || !b) return 0;
    for (int i = 0; i < a->count; i++)
        for (int j = 0; j < b->count; j++)
            if (priority_spans_intersect(&a->spans[i], &b->spans[j], NULL) ||
                priority_shared_exit(&a->spans[i], &b->spans[j], half_widths)) return 1;
    return 0;
}

static int priority_debt_precedes(const PriorityShape* shape, const PriorityVisit* ego,
                                  const PriorityVisit* other, const Entity* pose, double at) {
    if (other && other->exited <= at + 1e-7) return 0;
    if (!other || other->entered > at)
        return !shape->ring_points && !priority_inside(shape, pose->x, pose->y);
    if (shape->ring_points) return priority_circulating(shape, pose);
    return priority_gate_precedes(ego->role, ego->gate, other->role, other->gate, PRIORITY_EXIT_ORDER);
}

static const PriorityPath* priority_blocker_route(Drive* env, const PriorityShape* shape,
        const PriorityVisit* ego, const PriorityVisit* other, const Entity* pose, double at, double reach) {
    // Outside, each projected branch must reach a priority gate. Inside, the visit
    // already supplies the role and the lane projection can sit up to 4 m off the car.
    int inside = other && other->entered <= at;
    return priority_project_path(env, shape, pose, inside ? 4 : reach, inside ? NULL : ego,
                                 &env->priority_tracker->debt_search[1]);
}

static void priority_accrue_debts(Drive* env, int idx, const PriorityVisit* ego,
                                  const ActorObservationGrid* grid, double max_approach) {
    PriorityAreaState* area = &env->priority_tracker->areas[idx];
    const PriorityShape* shape = &priority_shapes[idx];
    Entity entry = priority_pose_at(&env->entities[ego->actor], ego->entered);
    const PriorityPath* route = priority_project_path(env, shape, &entry, 4, NULL, &env->priority_tracker->debt_search[0]);
    if (!route || !route->count) return;
    Entity center = {.x=(shape->xmin + shape->xmax)*.5f, .y=(shape->ymin + shape->ymax)*.5f, .respawn_timestep=-1};
    double radius = .5*hypot(shape->xmax - shape->xmin, shape->ymax - shape->ymin) + max_approach + 4;
    int candidates[MAX_AGENTS];
    int count = nearby_actor_indices(env, grid, &center, radius, candidates);
    for (int j = 0; j < count; j++) {
        int actor = candidates[j];
        const Entity* car = &env->entities[actor];
        if (actor == ego->actor || !car->active_agent || !priority_valid_vehicle(car)) continue;
        if (fabs(car->x - center.x) > radius || fabs(car->y - center.y) > radius) continue;
        Entity pose = priority_pose_at(car, ego->entered);
        double reach = hypot(pose.vx, pose.vy) * PRIORITY_LOOKAHEAD_SECONDS;
        if (!isfinite(reach) || pose.x < shape->xmin-reach-4 || pose.x > shape->xmax+reach+4 ||
            pose.y < shape->ymin-reach-4 || pose.y > shape->ymax+reach+4) continue;
        const PriorityVisit* other = priority_find_visit(area, actor);
        if (!priority_debt_precedes(shape, ego, other, &pose, ego->entered)) continue;
        const PriorityPath* other_route = priority_blocker_route(env, shape, ego, other, &pose, ego->entered, reach);
        if (!priority_routes_conflict(route, other_route, .5*(entry.width + car->width))) continue;
        if (area->debt_count == area->debt_capacity)
            area->debts = priority_grow(area->debts, &area->debt_capacity, sizeof(*area->debts));
        area->debts[area->debt_count++] = (PriorityDebt){.debtor=ego->actor, .blocker=actor, .approach_reach=reach};
    }
}

// Keep the part of each route actually driven since entry. Passing the crossing
// preserves the conflict, while a turn onto a separate route can release it.
static void priority_record_movement(const PriorityShape* shape, const Entity* car, double from, double until,
                                     PriorityDebt* debt, int side, double half_widths) {
    double x = car->prev_x, y = car->prev_y, dx = car->x-x, dy = car->y-y;
    double enter, leave;
    if ((!dx && !dy) || !priority_position(x,y) ||
        !priority_clip_segment_from(shape, x,y, car->x,car->y, from, &enter, &leave)) return;
    double first = fmax(from, enter), last = fmin(until, leave);
    if (last <= first) return;
    PriorityPath* path = &debt->driven[side];
    if (path->count == path->capacity)
        path->spans = priority_grow(path->spans, &path->capacity, sizeof(*path->spans));
    PrioritySpan* span = &path->spans[path->count++];
    *span = (PrioritySpan){x, y, dx, dy, first, last, leave <= until};
    PriorityPath movement = {.spans=span, .count=1};
    if (priority_routes_conflict(&movement, &debt->driven[1-side], half_widths)) debt->crossed = 1;
}

static int priority_keep_debt(Drive* env, int idx, PriorityDebt* debt, ActorObservationGrid* grid) {
    PriorityAreaState* area = &env->priority_tracker->areas[idx];
    const PriorityShape* shape = &priority_shapes[idx];
    PriorityVisit* ego = priority_find_visit(area, debt->debtor);
    const PriorityVisit* other = priority_find_visit(area, debt->blocker);
    const Entity* car = &env->entities[debt->debtor];
    const Entity* blocker = &env->entities[debt->blocker];
    if (!ego || ego->charged_scale >= 1.0f || ego->exited < 0 ||
        !blocker->active_agent || !priority_valid_vehicle(blocker)) return 0;
    const PriorityOverlap* overlap = priority_find_overlap(area, debt->debtor, debt->blocker);
    if (overlap && overlap->status == PRIORITY_EXEMPT) return 0;
    double at = fmin(ego->exited, 1);
    Entity blocker_pose = priority_pose_at(blocker, at);
    if (!priority_debt_precedes(shape, ego, other, &blocker_pose, at)) return 0;
    if (!debt->crossed) {
        double from = fmax(0, ego->entered), half_widths = .5*(car->width + blocker->width);
        priority_record_movement(shape, car, from, at, debt, 0, half_widths);
        priority_record_movement(shape, blocker, from, at, debt, 1, half_widths);
        if (!debt->crossed) {
            const PriorityPath* future = NULL;
            if (isinf(ego->exited))
                future = priority_project_path(env, shape, car, 4, NULL, &env->priority_tracker->debt_search[0]);
            const PriorityPath* blocker_future = priority_blocker_route(env, shape, ego, other, &blocker_pose,
                                                                       at, debt->approach_reach);
            if (!priority_routes_conflict(future, blocker_future, half_widths) &&
                !priority_routes_conflict(&debt->driven[0], blocker_future, half_widths) &&
                !priority_routes_conflict(future, &debt->driven[1], half_widths)) return 0;
        }
    }
    if (isinf(ego->exited)) return 1;
    if (priority_before_stop_line(env, ego, car)) return 0;

    const ActorObservationPartners* partners = visible_observation_actors(env, grid, ego->slot);
    if (priority_visible(car, partners, debt->blocker, env->timestep))
        priority_raise_visit_penalty(env, ego, 1.0f);
    return 0;
}

static void priority_free_debt(PriorityDebt* debt) {
    free(debt->driven[0].spans);
    free(debt->driven[1].spans);
}

#endif
