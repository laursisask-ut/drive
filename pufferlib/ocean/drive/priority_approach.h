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

#endif
