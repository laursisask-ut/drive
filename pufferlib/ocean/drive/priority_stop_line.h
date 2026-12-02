#ifndef DRIVE_PRIORITY_STOP_LINE_H
#define DRIVE_PRIORITY_STOP_LINE_H

#define PRIORITY_STOP_LINE_DISTANCE 5.0

// Project the bumper onto the car's current lane. If the nose extends past
// its end, only connected successors can contain the bumper.
static int priority_bumper_lane(const Drive* env, const Entity* car, double x, double y,
                                PriorityPathSearch* search, int* segment, double* fraction) {
    int start = car->current_lane_idx;
    if (start < 0 || start >= env->num_roads || env->static_road_entities[start].type != ROAD_LANE) return -1;
    search->count = 0;
    priority_queue_lane(search, (PriorityPathLane){.road=start});
    double best = INFINITY;
    int road = -1;
    for (int i = 0; i < search->count; i++) {
        int idx = search->lanes[i].road;
        const StaticRoadEntity* lane = &env->static_road_entities[idx];
        int last = lane->array_size - 1, nearest = -1;
        double nearest_d2 = INFINITY, projected = 0;
        for (int j = 0; j < last; j++) {
            double dx = lane->traj_x[j+1] - lane->traj_x[j], dy = lane->traj_y[j+1] - lane->traj_y[j];
            double length2 = dx*dx + dy*dy;
            if (length2 == 0) continue;
            double rx = x - lane->traj_x[j], ry = y - lane->traj_y[j];
            double along = (rx*dx + ry*dy) / length2;
            double t = fmin(1, fmax(0, along));
            rx -= t*dx;
            ry -= t*dy;
            double d2 = rx*rx + ry*ry;
            if (d2 < nearest_d2) { nearest_d2 = d2; nearest = j; projected = along; }
        }
        if (nearest < 0) continue;
        if (projected > 1 && lane->traj_x[nearest+1] == lane->traj_x[last] &&
                             lane->traj_y[nearest+1] == lane->traj_y[last]) {
            const Graph* graph = env->topology_graph;
            for (const AdjListNode* edge = graph ? graph->array[idx] : NULL; edge; edge = edge->next)
                priority_queue_lane(search, (PriorityPathLane){.road=edge->dest});
            continue;
        }
        if (nearest_d2 < best) {
            best = nearest_d2;
            road = idx;
            *segment = nearest;
            *fraction = fmin(1, fmax(0, projected));
        }
    }
    return road;
}

// Check the part of a directed segment reachable with the remaining budget.
// Charge gaps between lanelets in the same way as ordinary lane segments.
static int priority_stop_line_segment(const StaticRoadEntity* line, double x, double y,
        double end_x, double end_y, double start, double* remaining) {
    double dx = end_x - x, dy = end_y - y;
    double length = sqrt(dx*dx + dy*dy);
    if (length == 0) return 0;
    PrioritySpan lane = {.x=x, .y=y, .dx=dx, .dy=dy, .first=start, .last=1};
    for (int j = 1; j < line->array_size; j++) {
        double ax = line->traj_x[j-1], ay = line->traj_y[j-1];
        PrioritySpan bar = {.x=ax, .y=ay, .dx=line->traj_x[j]-ax, .dy=line->traj_y[j]-ay, .last=1};
        double t;
        if (priority_spans_intersect(&lane, &bar, &t)) {
            // Round the total distance once, at simulator precision, for the open 5 m boundary.
            float distance = (float)(PRIORITY_STOP_LINE_DISTANCE - *remaining + (t-start)*length);
            if (distance < PRIORITY_STOP_LINE_DISTANCE) return 1;
        }
    }
    *remaining -= (1-start)*length;
    return 0;
}

static int priority_before_stop_line(Drive* env, const PriorityVisit* visit, const Entity* car) {
    int bar = priority_gates[visit->gate].bar;
    int line_idx = bar < 0 ? -1 : env->priority_tracker->road_for_bar[bar];
    if (line_idx < 0) return 0;
    const StaticRoadEntity* line = &env->static_road_entities[line_idx];
    if (line->array_size < 2) return 0;
    double x = car->x + .5 * car->length * car->heading_x;
    double y = car->y + .5 * car->length * car->heading_y;
    PriorityPathSearch* search = &env->priority_tracker->path_search;
    int segment = 0;
    double fraction = 0;
    int road = priority_bumper_lane(env, car, x, y, search, &segment, &fraction);
    if (road < 0) return 0;

    search->count = 0;
    priority_queue_lane(search, (PriorityPathLane){.road=road, .remaining=PRIORITY_STOP_LINE_DISTANCE});
    for (int i = 0; i < search->count; i++) {
        PriorityPathLane branch = search->lanes[i];
        const StaticRoadEntity* lane = &env->static_road_entities[branch.road];
        int end = lane->array_size - 1;
        for (int j = i == 0 ? segment : 0; j < end && branch.remaining > 0; j++) {
            if (priority_stop_line_segment(line, lane->traj_x[j], lane->traj_y[j], lane->traj_x[j+1],
                    lane->traj_y[j+1], i == 0 && j == segment ? fraction : 0, &branch.remaining)) return 1;
        }
        if (branch.remaining <= 0 || !env->topology_graph) continue;
        for (const AdjListNode* edge = env->topology_graph->array[branch.road]; edge; edge = edge->next) {
            const StaticRoadEntity* next = &env->static_road_entities[edge->dest];
            double remaining = branch.remaining;
            if (priority_stop_line_segment(line, lane->traj_x[end], lane->traj_y[end],
                    next->traj_x[0], next->traj_y[0], 0, &remaining)) return 1;
            if (remaining > 0)
                priority_queue_lane(search, (PriorityPathLane){.road=edge->dest, .remaining=remaining});
        }
    }
    return 0;
}

#endif
