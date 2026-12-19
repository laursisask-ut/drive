#ifndef DRIVE_PRIORITY_CROSSWALK_GEOMETRY_H
#define DRIVE_PRIORITY_CROSSWALK_GEOMETRY_H

#define CROSSWALK_PADDING 1.0

static int crosswalk_contains(const PriorityShape* shape, double x, double y, double padding) {
    const PriorityPoint* p = shape->crosswalk;
    int inside = 0;
    for (int i = 0, j = shape->vertices - 1; i < shape->vertices; j = i++) {
        double dx = p[i].x - p[j].x, dy = p[i].y - p[j].y;
        double rx = x - p[j].x, ry = y - p[j].y;
        if ((p[i].y > y) != (p[j].y > y) && rx < ry * dx / dy) inside ^= 1;
        double length2 = dx*dx + dy*dy;
        double at = length2 ? fmax(0, fmin(1, (rx*dx + ry*dy) / length2)) : 0;
        rx -= at*dx; ry -= at*dy;
        if (rx*rx + ry*ry <= padding*padding) return 1;
    }
    return inside;
}

typedef struct { double lo, hi; } CrosswalkInterval;

static int crosswalk_interval_order(const void* a, const void* b) {
    double x = ((const CrosswalkInterval*)a)->lo, y = ((const CrosswalkInterval*)b)->lo;
    return (x > y) - (x < y);
}

// In coordinates along and perpendicular to the query line, intersect that line
// with the two end caps and two parallel sides of a buffered polygon edge.
static CrosswalkInterval crosswalk_edge_interval(double a, double h, double b, double k) {
    CrosswalkInterval range = {INFINITY, -INFINITY};
    const double r = CROSSWALK_PADDING;
    if (fmin(h,k) > r || fmax(h,k) < -r) return range;
    if (fabs(h) <= r) {
        double half = sqrt(fmax(0, r*r - h*h));
        range = (CrosswalkInterval){a - half, a + half};
    }
    if (fabs(k) <= r) {
        double half = sqrt(fmax(0, r*r - k*k));
        range.lo = fmin(range.lo, b - half);
        range.hi = fmax(range.hi, b + half);
    }
    double du = b-a, dv = k-h;
    if (dv != 0) {
        double scale = r / hypot(du, dv);
        for (int sign = -1; sign <= 1; sign += 2) {
            double t = -(h + sign*du*scale) / dv;
            if (t < 0 || t > 1) continue;
            double u = a + t*du - sign*dv*scale;
            range.lo = fmin(range.lo, u);
            range.hi = fmax(range.hi, u);
        }
    }
    return range;
}

// Return the first connected part of the padded footprint on [start, 1].
// The unbounded fractions distinguish a physical exit from a segment endpoint.
// Filling the gaps inside the original polygon preserves concave crosswalks.
static int crosswalk_clip(const PriorityShape* shape, double x, double y, double ex, double ey,
                          double start, double* entry, double* exit_at) {
    if (fmax(x,ex) < shape->xmin || fmin(x,ex) > shape->xmax ||
        fmax(y,ey) < shape->ymin || fmin(y,ey) > shape->ymax) return 0;
    double dx = ex-x, dy = ey-y, length = hypot(dx, dy);
    if (!length) {
        *entry = -INFINITY;
        *exit_at = INFINITY;
        return crosswalk_contains(shape, x, y, CROSSWALK_PADDING);
    }
    dx /= length; dy /= length;
    CrosswalkInterval edges[shape->vertices];
    int count = 0;
    const PriorityPoint* p = shape->crosswalk;
    double rx = p[shape->vertices-1].x-x, ry = p[shape->vertices-1].y-y;
    double a = rx*dx + ry*dy, h = ry*dx - rx*dy;
    for (int i = 0; i < shape->vertices; i++) {
        rx = p[i].x-x; ry = p[i].y-y;
        double b = rx*dx + ry*dy, k = ry*dx - rx*dy;
        CrosswalkInterval edge = crosswalk_edge_interval(a, h, b, k);
        if (edge.lo <= edge.hi) edges[count++] = edge;
        a = b; h = k;
    }
    if (!count) return 0;
    qsort(edges, count, sizeof(*edges), crosswalk_interval_order);
    CrosswalkInterval run = edges[0];
    for (int i = 1; ; i++) {
        if (i == count || edges[i].lo > run.hi) {
            double mid = i < count ? (run.hi + edges[i].lo)*.5 : 0;
            if (i == count || !crosswalk_contains(shape, x+mid*dx, y+mid*dy, 0)) {
                if (run.hi / length >= start && run.lo <= length) {
                    *entry = run.lo / length;
                    *exit_at = run.hi / length;
                    return 1;
                }
                if (i == count || edges[i].lo > length) return 0;
                run = edges[i];
                continue;
            }
        }
        run.hi = fmax(run.hi, edges[i].hi);
    }
}

// Keep a charged visit until the entire car clears the padded crossing.
static int crosswalk_touches_car(const PriorityShape* shape, const Entity* car) {
    if (crosswalk_contains(shape, car->x, car->y, CROSSWALK_PADDING)) return 1;
    double hx = car->heading_x, hy = car->heading_y;
    double half_length = .5 * car->length, half_width = .5 * car->width;
    double dx = shape->crosswalk[0].x - car->x, dy = shape->crosswalk[0].y - car->y;
    if (fabs(dx*hx + dy*hy) <= half_length && fabs(dy*hx - dx*hy) <= half_width) return 1;
    double x[4], y[4];
    for (int i = 0; i < 4; i++) {
        double along = offsets[i][0] * half_length, across = offsets[i][1] * half_width;
        x[i] = car->x + hx*along - hy*across;
        y[i] = car->y + hy*along + hx*across;
    }
    for (int i = 0, prev = 3; i < 4; prev = i++) {
        double enter, leave;
        if (crosswalk_clip(shape, x[prev], y[prev], x[i], y[i], 0, &enter, &leave)) return 1;
    }
    return 0;
}

// Lanelet exporters emit left then right boundaries. Some binary exports split
// each boundary into consecutive two-point records with a shared endpoint.
static int crosswalk_read_boundary(const Drive* env, int road, PriorityPoint** points, int* count, int* capacity) {
    *count = 0;
    int first = road;
    while (road < env->num_roads) {
        const StaticRoadEntity* side = &env->static_road_entities[road];
        if (side->type != CROSSWALK || !side->array_size) break;
        if (side->crosswalk_id != env->static_road_entities[first].crosswalk_id) break;
        if (*count && (side->array_size != 2 || (*points)[*count-1].x != side->traj_x[0] ||
                       (*points)[*count-1].y != side->traj_y[0])) break;
        for (int i = 0; i < side->array_size; i++) {
            PriorityPoint point = {side->traj_x[i], side->traj_y[i]};
            if (*count && (*points)[*count-1].x == point.x && (*points)[*count-1].y == point.y) continue;
            if (*count == *capacity) *points = priority_grow(*points, capacity, sizeof(**points));
            (*points)[(*count)++] = point;
        }
        road++;
        if (side->array_size != 2 || (*count > 2 && (*points)[0].x == (*points)[*count-1].x &&
                                                    (*points)[0].y == (*points)[*count-1].y)) break;
    }
    return road;
}

static int crosswalk_outline_vertices(const PriorityPoint* p, int n) {
    if (n < 3) return 0;
    if (p[0].x == p[n-1].x && p[0].y == p[n-1].y) return n-1;
    // Waymo stores the perimeter in one record, omitting the repeated first
    // point. Its opposite side runs back against the first edge. A lanelet
    // boundary by itself follows the crossing in one direction.
    double dx = p[1].x-p[0].x, dy = p[1].y-p[0].y;
    for (int i = 2; i < n; i++)
        if (dx*(p[i].x-p[i-1].x) + dy*(p[i].y-p[i-1].y) < 0) return n;
    return 0;
}

static int crosswalk_order(const void* a, const void* b) {
    float x = ((const PriorityCrosswalk*)a)->shape.xmin, y = ((const PriorityCrosswalk*)b)->shape.xmin;
    return (x > y) - (x < y);
}

// Only bind crossings whose controller is present in this map. Old road
// records have no lanelet ID, so match their footprint in Tartu coordinates.
static void crosswalk_bind_light(const Drive* env, PriorityCrosswalk* area, int lanelet_id) {
    float x = (area->shape.xmin + area->shape.xmax) * .5f;
    float y = (area->shape.ymin + area->shape.ymax) * .5f;
    for (int i = 0; i < env->num_light_controllers; i++) {
        const TrafficLightController* controller = &env->light_controllers[i];
        const SignalCrosswalk* crossings = controller->plan->crosswalks;
        if (!crossings) continue;
        for (int col = 0; crossings[col].lanelet_id; col++) {
            const SignalCrosswalk* crossing = &crossings[col];
            bool matches = lanelet_id ? crossing->lanelet_id == lanelet_id :
                fabsf(crossing->x - x) < .05f && fabsf(crossing->y - y) < .05f;
            if (!matches) continue;
            area->controller = controller;
            area->column = col;
            return;
        }
    }
}

static void crosswalk_load_shapes(Drive* env, PriorityTracker* tracker) {
    PriorityPoint *left = NULL, *right = NULL;
    int left_cap = 0, right_cap = 0, capacity = 0;
    for (int road = 0; road < env->num_roads;) {
        if (env->static_road_entities[road].type != CROSSWALK ||
            env->static_road_entities[road].array_size < 1) { road++; continue; }
        int lanelet_id = env->static_road_entities[road].crosswalk_id;
        int nl, nr = 0;
        road = crosswalk_read_boundary(env, road, &left, &nl, &left_cap);
        if (nl < 2) continue;
        int outline = crosswalk_outline_vertices(left, nl);
        if (outline) nl = outline;
        else {
            if (road == env->num_roads || env->static_road_entities[road].crosswalk_id != lanelet_id) continue;
            int next = crosswalk_read_boundary(env, road, &right, &nr, &right_cap);
            if (nr < 2 || crosswalk_outline_vertices(right, nr)) continue;
            // Cropping can omit one side. Only pair co-directed boundaries
            // whose longitudinal extents overlap, in the exported left/right order.
            double dx = left[nl-1].x-left[0].x, dy = left[nl-1].y-left[0].y;
            double ax = right[0].x-left[0].x, ay = right[0].y-left[0].y;
            double bx = right[nr-1].x-left[0].x, by = right[nr-1].y-left[0].y;
            if (dx*(bx-ax)+dy*(by-ay) <= 0 || ax*dx+ay*dy >= dx*dx+dy*dy ||
                bx*dx+by*dy <= 0 || dx*(ay+by)-dy*(ax+bx) >= 0) continue;
            road = next;
        }
        if (tracker->crosswalk_count == capacity)
            tracker->crosswalks = priority_grow(tracker->crosswalks, &capacity, sizeof(*tracker->crosswalks));
        PriorityCrosswalk* area = &tracker->crosswalks[tracker->crosswalk_count++];
        *area = (PriorityCrosswalk){0};
        PriorityShape* shape = &area->shape;
        shape->vertices = nl + nr;
        shape->crosswalk = malloc(shape->vertices * sizeof(*left));
        if (!shape->crosswalk) abort();
        memcpy(shape->crosswalk, left, nl * sizeof(*left));
        for (int i = 0; i < nr; i++) shape->crosswalk[nl+i] = right[nr-1-i];
        shape->xmin = shape->ymin = INFINITY;
        shape->xmax = shape->ymax = -INFINITY;
        for (int i = 0; i < shape->vertices; i++) {
            PriorityPoint p = shape->crosswalk[i];
            shape->xmin = fmin(shape->xmin, p.x-CROSSWALK_PADDING);
            shape->ymin = fmin(shape->ymin, p.y-CROSSWALK_PADDING);
            shape->xmax = fmax(shape->xmax, p.x+CROSSWALK_PADDING);
            shape->ymax = fmax(shape->ymax, p.y+CROSSWALK_PADDING);
        }
        crosswalk_bind_light(env, area, lanelet_id);
        tracker->max_crosswalk_width = fmax(tracker->max_crosswalk_width, shape->xmax-shape->xmin);
    }
    free(left);
    free(right);
    if (tracker->crosswalk_count)
        qsort(tracker->crosswalks, tracker->crosswalk_count, sizeof(*tracker->crosswalks), crosswalk_order);
}

#endif
