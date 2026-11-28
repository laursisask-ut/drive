#ifndef DRIVE_PRIORITY_PATHS_H
#define DRIVE_PRIORITY_PATHS_H

// Index turn lanes that share an incoming lane. At a fork their centerlines
// can run under the same vehicle for several metres before they separate.
static Graph* priority_fork_alternatives(const Graph* topology) {
    Graph* alternatives = NULL;
    for (int road = 0; topology && road < topology->V; road++) {
        const struct AdjListNode* turns = topology->array[road];
        if (!turns || !turns->next) continue;
        if (!alternatives) alternatives = createGraph(topology->V);
        for (const struct AdjListNode* a = turns; a; a = a->next) {
            for (const struct AdjListNode* b = turns; b; b = b->next) {
                if (a->dest == b->dest) continue;
                struct AdjListNode** link = &alternatives->array[a->dest];
                while (*link && (*link)->dest != b->dest) link = &(*link)->next;
                if (!*link) *link = newAdjListNode(b->dest);
            }
        }
    }
    return alternatives;
}

static void priority_free_path_search(PriorityPathSearch* search) {
    free(search->paths[0].spans);
    free(search->paths[1].spans);
    free(search->lanes);
}

static int priority_spans_intersect(const PrioritySpan* a, const PrioritySpan* b) {
    double rx = b->x - a->x, ry = b->y - a->y;
    double det = a->dx * b->dy - a->dy * b->dx;
    double u = rx * a->dy - ry * a->dx;
    if (det != 0) {
        double at = (rx * b->dy - ry * b->dx) / det, bt = u / det;
        return at >= a->first && at <= a->last && bt >= b->first && bt <= b->last;
    }
    if (u != 0) return 0;
    // Project B's endpoints into A's parameter interval on its longer axis.
    int use_x = fabs(a->dx) >= fabs(a->dy);
    double offset = use_x ? rx / a->dx : ry / a->dy;
    double scale = use_x ? b->dx / a->dx : b->dy / a->dy;
    double first = offset + scale * b->first, last = offset + scale * b->last;
    return fmax(first, last) >= a->first && fmin(first, last) <= a->last;
}

// Before entry only an eligible approach may lead into the area. Once inside
// (infinite approach_left), stop a branch at its first outward crossing.
static int priority_trace_segment(const Drive* env, const PriorityShape* shape, PriorityPath* path,
                                  const PriorityVisit* entrant, double* approach_left,
                                  double x, double y, double end_x, double end_y, double start) {
    double dx = end_x - x, dy = end_y - y;
    if (dx == 0 && dy == 0) return 1;
    double enter, leave;
    if (!priority_clip_segment_from(shape, x, y, end_x, end_y, start, &enter, &leave)) {
        if (isinf(*approach_left)) return 0;
        *approach_left -= (1 - start) * hypot(dx, dy);
        return *approach_left >= 0;
    }
    double first = fmax(start, enter);
    if (isfinite(*approach_left)) {
        double length = hypot(dx, dy);
        if ((first - start) * length > *approach_left) return 0;
        if (entrant) {
            int gate = priority_gate_at(shape, x + first*dx, y + first*dy, dx/length, dy/length, 0);
            if (gate < 0 || !priority_gate_precedes(entrant->role, entrant->gate, priority_role(env, gate), gate))
                return 0;
        }
        *approach_left = INFINITY;
    }
    if (path->count == path->capacity)
        path->spans = priority_grow(path->spans, &path->capacity, sizeof(*path->spans));
    path->spans[path->count++] = (PrioritySpan){x, y, dx, dy, first, fmin(1, leave), leave <= 1};
    return leave >= 1;
}

static void priority_queue_lane(PriorityPathSearch* search, int road, double approach_left) {
    // Reconverging branches and a full lap of a roundabout cover a lane only
    // once. A shorter approach may still reach an entry that a longer one missed.
    for (int i = 0; i < search->count; i++)
        if (search->lanes[i].road == road && search->lanes[i].approach_left >= approach_left) return;
    if (search->count == search->capacity)
        search->lanes = priority_grow(search->lanes, &search->capacity, sizeof(*search->lanes));
    search->lanes[search->count++] = (PriorityPathLane){road, approach_left};
}

static void priority_trace_lane(const Drive* env, const PriorityShape* shape, const PriorityVisit* entrant,
                                PriorityPathSearch* search, PriorityPath* path, int road, int segment,
                                double fraction, double approach_left) {
    const StaticRoadEntity* lane = &env->static_road_entities[road];
    int end = lane->array_size - 1;
    for (; segment < end; segment++, fraction = 0) {
        if (!priority_trace_segment(env, shape, path, entrant, &approach_left, lane->traj_x[segment],
                lane->traj_y[segment], lane->traj_x[segment+1], lane->traj_y[segment+1], fraction)) return;
    }
    if (!env->topology_graph) return;
    for (const struct AdjListNode* edge = env->topology_graph->array[road]; edge; edge = edge->next) {
        const StaticRoadEntity* next = &env->static_road_entities[edge->dest];
        double remaining = approach_left;
        if (priority_trace_segment(env, shape, path, entrant, &remaining, lane->traj_x[end], lane->traj_y[end],
                                   next->traj_x[0], next->traj_y[0], 0))
            priority_queue_lane(search, edge->dest, remaining);
    }
}

static void priority_trace_start(const Drive* env, const PriorityShape* shape, const PriorityVisit* entrant,
                                 PriorityPathSearch* search, PriorityPath* path, int road, int segment,
                                 double fraction, double approach_left, int exiting) {
    const StaticRoadEntity* start = &env->static_road_entities[road];
    if (exiting) {
        // Physical exits are sampled at the polygon boundary. The projected
        // vehicle center can be just beyond its lane's last in-area point.
        double enter, leave;
        if (priority_clip_segment(shape, start->traj_x[segment], start->traj_y[segment],
                                  start->traj_x[segment+1], start->traj_y[segment+1], &enter, &leave))
            fraction = fmin(fraction, leave);
    }
    float x = start->traj_x[segment] + fraction * (start->traj_x[segment+1] - start->traj_x[segment]);
    float y = start->traj_y[segment] + fraction * (start->traj_y[segment+1] - start->traj_y[segment]);
    if (!entrant && priority_inside(shape, x, y)) approach_left = INFINITY;
    priority_trace_lane(env, shape, entrant, search, path, road, segment, fraction, approach_left);
}

static void priority_collect_lane_paths(Drive* env, const PriorityShape* shape, const Entity* pose, float width,
                                        int road, int segment, float fraction, double approach_left,
                                        const PriorityVisit* entrant, int exiting, PriorityPathSearch* search,
                                        PriorityPath* path) {
    path->count = search->count = 0;
    if (road < 0) return;
    priority_trace_start(env, shape, entrant, search, path, road, segment, fraction, approach_left, exiting);
    const Graph* forks = env->priority_tracker->fork_alternatives;
    for (const struct AdjListNode* alt = forks ? forks->array[road] : NULL; alt; alt = alt->next) {
        const StaticRoadEntity* lane = &env->static_road_entities[alt->dest];
        float best = INFINITY;
        for (int j = 0; j+1 < lane->array_size; j++) {
            float projected;
            float distance = trajectory_lane_distance(pose, lane, j, INFINITY, &projected);
            if (distance < best) { best = distance; segment = j; fraction = projected; }
        }
        if (best <= .5f * width)
            priority_trace_start(env, shape, entrant, search, path, alt->dest, segment, fraction, approach_left, exiting);
    }
    // Only complete successor lanes are deduplicated. A ring can still reach
    // the prefix behind the projected station after a full lap.
    for (int cursor = 0; cursor < search->count; cursor++) {
        PriorityPathLane next = search->lanes[cursor];
        priority_trace_lane(env, shape, entrant, search, path, next.road, 0, 0, next.approach_left);
    }
}

static void priority_collect_path(Drive* env, const PriorityShape* shape, const PriorityVisit* visit,
                                  const PriorityVisit* entrant, float at, PriorityPathSearch* search, PriorityPath* path) {
    const Entity* car = &env->entities[visit->actor];
    Entity pose = {.x=car->x, .y=car->y, .heading_x=car->heading_x, .heading_y=car->heading_y};
    if (at != 1) {
        pose.x = car->prev_x + at * (car->x - car->prev_x);
        pose.y = car->prev_y + at * (car->y - car->prev_y);
    }
    int segment = -1;
    float fraction = 0;
    int road = trajectory_start_lane(env, &pose, &segment, &fraction, env->topology_graph);
    // At a physical gate the projection can still be just outside the area.
    double approach_left = 4;
    if (visit->approach == PRIORITY_APPROACHING || (visit->approach == PRIORITY_ARRIVING && at < visit->entered))
        approach_left += fmax(visit->route_distance, hypot(car->vx, car->vy) * PRIORITY_LOOKAHEAD_SECONDS);
    else
        entrant = NULL;
    int exiting = !visit->seen && at == visit->exited;
    priority_collect_lane_paths(env, shape, &pose, car->width, road, segment, fraction, approach_left,
                                entrant, exiting, search, path);
}

static int priority_shared_exit(const PrioritySpan* a, const PrioritySpan* b, double combined_half_width) {
    if (!a->exits || !b->exits || a->dx*b->dx + a->dy*b->dy <= 0) return 0;
    // Two turn centerlines can leave the polygon separately and join the
    // same outgoing lane beyond it. Compare the space needed at the boundary.
    double dx = (a->x + a->last*a->dx) - (b->x + b->last*b->dx);
    double dy = (a->y + a->last*a->dy) - (b->y + b->last*b->dy);
    return dx*dx + dy*dy <= combined_half_width*combined_half_width;
}

static int priority_paths_conflict(Drive* env, const PriorityShape* shape, const PriorityVisit* ego,
                                   const PriorityVisit* other, float at) {
    PriorityPathSearch* search = &env->priority_tracker->path_search;
    PriorityPath *a = &search->paths[0], *b = &search->paths[1];
    priority_collect_path(env, shape, ego, NULL, at, search, a);
    if (!a->count) return 0;
    priority_collect_path(env, shape, other, ego, at, search, b);
    double half_widths = .5 * (env->entities[ego->actor].width + env->entities[other->actor].width);
    for (int i = 0; i < a->count; i++)
        for (int j = 0; j < b->count; j++)
            if (priority_spans_intersect(&a->spans[i], &b->spans[j]) ||
                priority_shared_exit(&a->spans[i], &b->spans[j], half_widths)) return 1;
    return 0;
}

#endif
