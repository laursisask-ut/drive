#ifndef PUFFER_DRIVE_MAPGEN_GEOMETRY_H
#define PUFFER_DRIVE_MAPGEN_GEOMETRY_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace mapgen {

using Point = std::array<double, 2>;
using Dimensions = std::array<double, 3>;

struct Pose {
    double x, y, heading, cos_h, sin_h;

    Pose(double x, double y, double heading)
        : x(x), y(y), heading(heading), cos_h(std::cos(heading)), sin_h(std::sin(heading)) {}

    Pose lateral(double offset) const {
        Pose moved = *this;
        moved.x -= sin_h * offset;
        moved.y += cos_h * offset;
        return moved;
    }
};

struct Box {
    Pose pose;
    double half_width, half_length;

    bool overlaps(const Box& other) const {
        const double dx = other.pose.x - pose.x, dy = other.pose.y - pose.y;
        const double c = std::abs(pose.cos_h * other.pose.cos_h + pose.sin_h * other.pose.sin_h);
        const double s = std::abs(pose.cos_h * other.pose.sin_h - pose.sin_h * other.pose.cos_h);
        // Project the center separation and both half-extents onto each box's axes.
        return std::abs(dx * pose.cos_h + dy * pose.sin_h) <= half_length + other.half_length*c + other.half_width*s
            && std::abs(dy * pose.cos_h - dx * pose.sin_h) <= half_width + other.half_length*s + other.half_width*c
            && std::abs(dx * other.pose.cos_h + dy * other.pose.sin_h) <= other.half_length + half_length*c + half_width*s
            && std::abs(dy * other.pose.cos_h - dx * other.pose.sin_h) <= other.half_width + half_length*s + half_width*c;
    }
};

struct Bounds {
    double xmin, xmax, ymin, ymax;
};

inline Bounds bounds(const Box& box) {
    const Pose& p = box.pose;
    double dx = std::abs(p.cos_h) * box.half_length + std::abs(p.sin_h) * box.half_width;
    double dy = std::abs(p.sin_h) * box.half_length + std::abs(p.cos_h) * box.half_width;
    return {p.x - dx, p.x + dx, p.y - dy, p.y + dy};
}

struct CellBounds { int x1, x2, y1, y2; };

struct GridLayout {
    double cell_size;
    int x0 = 0, y0 = 0, width = 0, height = 0;

    CellBounds cells(Bounds b) const {
        return {int(std::floor(b.xmin / cell_size)), int(std::floor(b.xmax / cell_size)),
                int(std::floor(b.ymin / cell_size)), int(std::floor(b.ymax / cell_size))};
    }

    int slot(int x, int y) const {
        if (x < x0 || y < y0 || x >= x0 + width || y >= y0 + height) return -1;
        return (y - y0)*width + x - x0;
    }
};

class Grid {
    // Store per-cell lists in one vector. Episode construction then allocates
    // a handful of buffers instead of a hash node and a vector for each cell.
    struct Entry { int value, next; };
    std::vector<int> heads;
    std::vector<Entry> entries;
    std::unordered_map<uint64_t, int> outside;
    static uint64_t key(int x, int y) { return (uint64_t(uint32_t(x)) << 32) | uint32_t(y); }

public:
    GridLayout layout;
    explicit Grid(GridLayout layout, size_t reserve = 0)
        : heads(size_t(layout.width)*layout.height, -1), layout(layout) {
        entries.reserve(reserve);
    }

    void insert(Bounds b, int index) {
        auto [x1, x2, y1, y2] = layout.cells(b);
        for (int x = x1; x <= x2; ++x) {
            for (int y = y1; y <= y2; ++y) {
                int slot = layout.slot(x, y);
                int& head = slot >= 0 ? heads[slot] : outside.try_emplace(key(x,y), -1).first->second;
                entries.push_back({index, head});
                head = int(entries.size() - 1);
            }
        }
    }

    template<typename Predicate>
    bool any(Bounds b, Predicate matches) const {
        auto [x1, x2, y1, y2] = layout.cells(b);
        for (int x = x1; x <= x2; ++x) {
            for (int y = y1; y <= y2; ++y) {
                int slot = layout.slot(x, y);
                int head;
                if (slot >= 0) {
                    head = heads[slot];
                } else {
                    auto it = outside.find(key(x,y));
                    if (it == outside.end()) continue;
                    head = it->second;
                }
                for (int i = head; i >= 0; i = entries[i].next)
                    if (matches(entries[i].value)) return true;
            }
        }
        return false;
    }
};

struct Segment {
    Point start, end;
    int64_t border_id;
    int index;

    // Clip the closed segment against both slabs in the vehicle's local frame.
    bool intersects(const Box& box) const {
        const Pose& p = box.pose;
        double sx = start[0] - p.x, sy = start[1] - p.y;
        double ex = end[0] - p.x, ey = end[1] - p.y;
        double low = 0, high = 1;
        auto clip = [&](double a, double b, double extent) {
            double delta = b - a;
            if (std::abs(delta) < 1e-12) return std::abs(a) <= extent;
            double t1 = (-extent - a)/delta, t2 = (extent - a)/delta;
            low = std::max(low, std::min(t1, t2));
            high = std::min(high, std::max(t1, t2));
            return low <= high;
        };
        return clip(sx*p.cos_h + sy*p.sin_h, ex*p.cos_h + ey*p.sin_h, box.half_length)
            && clip(-sx*p.sin_h + sy*p.cos_h, -ex*p.sin_h + ey*p.cos_h, box.half_width);
    }
};

struct Lane {
    std::vector<Point> points;
    std::vector<double> offsets;
    std::vector<int> following;
    double length, speed;

    Point point_at(double offset) const {
        const auto it = std::lower_bound(offsets.begin() + 1, offsets.end(), offset);
        if (it == offsets.end()) return points.back();
        size_t i = it - offsets.begin();
        double span = offsets[i] - offsets[i-1];
        double t = span ? (offset - offsets[i-1]) / span : 0;
        return {points[i-1][0] + t*(points[i][0] - points[i-1][0]),
                points[i-1][1] + t*(points[i][1] - points[i-1][1])};
    }
};

struct Spawn { Pose pose; int lane; double offset; };
struct Parking {
    Pose pose;
    int64_t border_id;
    int sign, first, end;
    double border_min, border_max;
};

struct Rules {
    double cell_size, width_margin, length_margin, clearance;
    double parking_max_length, parking_overhang, parking_gap, obstacle_max_area;
    int pedestrians_per_route, waiting_pedestrians;
    std::array<double, 2> waiting_setback;
};

struct Geometry {
    Rules rules;
    Grid borders;
    std::vector<Segment> segments;
    std::vector<Lane> lanes;
    std::vector<Spawn> spawns;
    std::vector<Parking> parking;
    std::vector<Point> obstacles;
    std::vector<std::vector<Pose>> crosswalk_spawns;

    explicit Geometry(Rules rules) : rules(rules), borders(GridLayout{rules.cell_size}) {}

    bool border_collision(const Box& box, const Parking* ignore = nullptr) const {
        return borders.any(bounds(box), [&](int i) {
            const Segment& s = segments[i];
            if (ignore && s.border_id == ignore->border_id && s.index >= ignore->first && s.index < ignore->end)
                return false;
            return s.intersects(box);
        });
    }
};

class Occupancy {
    const Rules& rules;
    Grid grid;
    std::vector<Box> boxes;

    Box safety_box(const Pose& pose, const Dimensions& dims) const {
        return {pose, (dims[0] + rules.width_margin)/2, (dims[1] + rules.length_margin)/2};
    }

public:
    Occupancy(const Geometry& g, int count) : rules(g.rules), grid(g.borders.layout, 3*count) {
        boxes.reserve(count);
    }

    bool collides(const Pose& pose, const Dimensions& dims) const {
        Box box = safety_box(pose, dims);
        return grid.any(bounds(box), [&](int i) { return box.overlaps(boxes[i]); });
    }

    void place(const Pose& pose, const Dimensions& dims) {
        boxes.push_back(safety_box(pose, dims));
        grid.insert(bounds(boxes.back()), int(boxes.size() - 1));
    }
};

} // namespace mapgen
#endif
