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
    free(search->path.spans);
    free(search->lanes);
}

static int priority_spans_intersect(const PrioritySpan* a, const PrioritySpan* b, double* first_on_a) {
    double rx = b->x - a->x, ry = b->y - a->y;
    double det = a->dx * b->dy - a->dy * b->dx;
    double u = rx * a->dy - ry * a->dx;
    if (det != 0) {
        double at = (rx * b->dy - ry * b->dx) / det, bt = u / det;
        if (first_on_a) *first_on_a = at;
        return at >= a->first && at <= a->last && bt >= b->first && bt <= b->last;
    }
    if (u != 0) return 0;
    // Project B's endpoints into A's parameter interval on its longer axis.
    int use_x = fabs(a->dx) >= fabs(a->dy);
    double offset = use_x ? rx / a->dx : ry / a->dy;
    double scale = use_x ? b->dx / a->dx : b->dy / a->dy;
    double first = offset + scale * b->first, last = offset + scale * b->last;
    if (first_on_a) *first_on_a = fmax(a->first, fmin(first, last));
    return fmax(first, last) >= a->first && fmin(first, last) <= a->last;
}

// Spend the distance budget along the approach, lane segments and gaps between
// lanes. Each fork inherits its own remaining distance.
static int priority_trace_segment(const Drive* env, const PriorityShape* shape, PriorityPath* path,
                                  const PriorityVisit* entrant, PriorityPathLane* branch,
                                  double x, double y, double end_x, double end_y, double start) {
    double dx = end_x - x, dy = end_y - y;
    if (dx == 0 && dy == 0) return 1;
    double length = hypot(dx, dy), enter, leave;
    if (!priority_clip_segment_from(shape, x, y, end_x, end_y, start, &enter, &leave)) {
        branch->remaining -= (1 - start) * length;
        return !branch->inside && branch->remaining >= 0;
    }
    double first = fmax(start, enter);
    double to_entry = (first - start) * length;
    if (to_entry > branch->remaining) return 0;
    double remaining = branch->remaining - to_entry;
    if (!branch->inside && entrant) {
        int gate = priority_gate_at(shape, x + first*dx, y + first*dy, dx/length, dy/length, 0);
        if (gate < 0) return 0;
        int role = priority_role(env, gate);
        if (remaining > path->remaining_at_entry || (remaining == path->remaining_at_entry && role != PRIORITY_MAIN)) {
            path->entry_gate = gate;
            path->remaining_at_entry = remaining;
        }
        if (!priority_gate_precedes(entrant->role, entrant->gate, role, gate, path->check)) return 0;
    }
    branch->inside = 1;
    // Exit order considers the full crossing if the approach reaches the gate in time.
    if (path->check == PRIORITY_EXIT_ORDER) branch->remaining = INFINITY;
    double last = fmin(1, fmin(leave, start + branch->remaining / length));
    if (path->count == path->capacity)
        path->spans = priority_grow(path->spans, &path->capacity, sizeof(*path->spans));
    path->spans[path->count++] = (PrioritySpan){x, y, dx, dy, first, last, leave <= last, remaining};
    branch->remaining -= (1 - start) * length;
    return leave >= 1 && branch->remaining >= 0;
}

static void priority_queue_lane(PriorityPathSearch* search, PriorityPathLane branch) {
    // A shorter route to a shared successor can reach farther. A full lap
    // or a zero-length cycle cannot extend a path already explored.
    for (int i = 0; i < search->count; i++) {
        const PriorityPathLane* prev = &search->lanes[i];
        if (prev->road == branch.road && prev->inside == branch.inside && prev->remaining >= branch.remaining) return;
    }
    if (search->count == search->capacity)
        search->lanes = priority_grow(search->lanes, &search->capacity, sizeof(*search->lanes));
    search->lanes[search->count++] = branch;
}

static void priority_trace_lane(const Drive* env, const PriorityShape* shape, const PriorityVisit* entrant,
                                PriorityPathSearch* search, PriorityPathLane branch, int segment, double fraction) {
    const StaticRoadEntity* lane = &env->static_road_entities[branch.road];
    int end = lane->array_size - 1;
    for (; segment < end; segment++, fraction = 0) {
        if (!priority_trace_segment(env, shape, &search->path, entrant, &branch, lane->traj_x[segment],
                lane->traj_y[segment], lane->traj_x[segment+1], lane->traj_y[segment+1], fraction)) return;
    }
    if (!env->topology_graph) return;
    for (const struct AdjListNode* edge = env->topology_graph->array[branch.road]; edge; edge = edge->next) {
        const StaticRoadEntity* next = &env->static_road_entities[edge->dest];
        PriorityPathLane successor = branch;
        successor.road = edge->dest;
        if (priority_trace_segment(env, shape, &search->path, entrant, &successor, lane->traj_x[end],
                                   lane->traj_y[end], next->traj_x[0], next->traj_y[0], 0))
            priority_queue_lane(search, successor);
    }
}

static void priority_trace_start(const Drive* env, const PriorityShape* shape, const PriorityVisit* entrant,
                                 PriorityPathSearch* search, int road, int segment, double fraction, double reach) {
    const StaticRoadEntity* lane = &env->static_road_entities[road];
    float x = lane->traj_x[segment] + fraction * (lane->traj_x[segment+1] - lane->traj_x[segment]);
    float y = lane->traj_y[segment] + fraction * (lane->traj_y[segment+1] - lane->traj_y[segment]);
    int inside = !entrant && priority_inside(shape, x, y);
    PriorityPathLane branch = {.road=road, .inside=inside, .remaining=reach};
    priority_trace_lane(env, shape, entrant, search, branch, segment, fraction);
}

static void priority_collect_lane_paths(Drive* env, const PriorityShape* shape, const Entity* pose,
                                        int road, int segment, float fraction, double reach,
                                        const PriorityVisit* entrant, PriorityPathSearch* search) {
    search->path.count = search->count = 0;
    search->path.entry_gate = -1;
    search->path.remaining_at_entry = -1;
    if (road < 0) return;
    priority_trace_start(env, shape, entrant, search, road, segment, fraction, reach);
    const Graph* forks = env->priority_tracker->fork_alternatives;
    for (const struct AdjListNode* alt = forks ? forks->array[road] : NULL; alt; alt = alt->next) {
        const StaticRoadEntity* lane = &env->static_road_entities[alt->dest];
        float best = INFINITY;
        for (int j = 0; j+1 < lane->array_size; j++) {
            float projected;
            float distance = trajectory_lane_distance(pose, lane, j, INFINITY, &projected);
            if (distance < best) { best = distance; segment = j; fraction = projected; }
        }
        float width = search->path.check == PRIORITY_EXIT_ORDER ? pose->width :
            fminf(pose->width, PRIORITY_MAIN_CORRIDOR_MAX_WIDTH);
        if (best <= .5f * width)
            priority_trace_start(env, shape, entrant, search, alt->dest, segment, fraction, reach);
    }
    for (int cursor = 0; cursor < search->count; cursor++)
        priority_trace_lane(env, shape, entrant, search, search->lanes[cursor], 0, 0);
}

static int priority_shared_exit(const PrioritySpan* a, const PrioritySpan* b, double combined_half_width) {
    if (!a->exits || !b->exits || a->dx*b->dx + a->dy*b->dy <= 0) return 0;
    // Two turn centerlines can leave the polygon separately and join the
    // same outgoing lane beyond it. Compare the space needed at the boundary.
    double dx = (a->x + a->last*a->dx) - (b->x + b->last*b->dx);
    double dy = (a->y + a->last*a->dy) - (b->y + b->last*b->dy);
    return dx*dx + dy*dy <= combined_half_width*combined_half_width;
}

#endif
