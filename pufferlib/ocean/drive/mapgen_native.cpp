#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstring>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <tuple>
#include "entity.h"
#include "mapgen_geometry.h"

namespace py = pybind11;
namespace mapgen {

constexpr double pi = 3.14159265358979323846;

static Pose pose_from(std::array<double, 3> xyz) { return {xyz[0], xyz[1], xyz[2]}; }

static Geometry read_geometry(py::iterable lanes, py::iterable spawns, py::iterable parking,
                              py::iterable borders, py::array_t<float> obstacles, py::dict rules,
                              py::iterable crosswalk_spawns) {
    Geometry g({rules["cell_size"].cast<double>(), rules["width_margin"].cast<double>(),
                rules["length_margin"].cast<double>(), rules["clearance"].cast<double>(),
                rules["parking_max_length"].cast<double>(), rules["parking_overhang"].cast<double>(),
                rules["parking_gap"].cast<double>(), rules["obstacle_max_area"].cast<double>(),
                rules["pedestrians_per_route"].cast<int>(), rules.attr("get")("waiting_pedestrians", 0).cast<int>(),
                rules.attr("get")("waiting_setback", py::make_tuple(0., 0.)).cast<std::array<double, 2>>()});
    for (auto area : crosswalk_spawns) {
        auto& poses = g.crosswalk_spawns.emplace_back();
        for (auto pose : py::reinterpret_borrow<py::iterable>(area))
            poses.push_back(pose_from(pose.cast<std::array<double, 3>>()));
    }
    if (g.rules.waiting_pedestrians < 0 || size_t(g.rules.waiting_pedestrians) > g.crosswalk_spawns.size())
        throw py::value_error("Waiting pedestrian target must be within the number of crosswalks");
    for (auto item : lanes) {
        auto [points, following, length, speed] =
            item.cast<std::tuple<std::vector<Point>, std::vector<int>, double, double>>();
        if (points.empty()) throw py::value_error("Empty lane centerline");
        std::vector<double> offsets(points.size());
        for (size_t i = 1; i < points.size(); ++i) {
            double dx = points[i][0] - points[i-1][0], dy = points[i][1] - points[i-1][1];
            offsets[i] = offsets[i-1] + std::sqrt(dx*dx + dy*dy);
        }
        g.lanes.push_back({std::move(points), std::move(offsets), std::move(following), length, speed});
    }
    for (const Lane& lane : g.lanes)
        for (int next : lane.following)
            if (next < 0 || size_t(next) >= g.lanes.size()) throw py::value_error("Invalid successor lane");
    for (auto item : spawns) {
        auto [pose, lane, offset] = item.cast<std::tuple<Dimensions, int, double>>();
        if (lane < 0 || size_t(lane) >= g.lanes.size()) throw py::value_error("Invalid spawn lane");
        g.spawns.push_back({pose_from(pose), lane, offset});
    }
    for (auto item : parking) {
        auto [pose, id, sign, first, end, low, high] =
            item.cast<std::tuple<Dimensions, int64_t, int, int, int, double, double>>();
        g.parking.push_back({pose_from(pose), id, sign, first, end, low, high});
    }
    Bounds extent{};
    for (auto item : borders) {
        auto [points, key] = item.cast<std::pair<std::array<Point, 2>, std::pair<int64_t, int>>>();
        auto [a, b] = points;
        if (g.segments.empty()) extent = {a[0], a[0], a[1], a[1]};
        extent.xmin = std::min({extent.xmin, a[0], b[0]});
        extent.xmax = std::max({extent.xmax, a[0], b[0]});
        extent.ymin = std::min({extent.ymin, a[1], b[1]});
        extent.ymax = std::max({extent.ymax, a[1], b[1]});
        g.segments.push_back({a, b, key.first, key.second});
    }
    auto [x1, x2, y1, y2] = g.borders.layout.cells(extent);
    int width = x2 - x1 + 1, height = y2 - y1 + 1;
    // For sparse maps, avoid allocating the entire bounding rectangle.
    if (int64_t(width)*height <= int64_t(g.segments.size())*8)
        g.borders = Grid({g.rules.cell_size, x1, y1, width, height}, 2*g.segments.size());
    for (size_t i = 0; i < g.segments.size(); ++i) {
        const auto& a = g.segments[i].start;
        const auto& b = g.segments[i].end;
        g.borders.insert({std::min(a[0], b[0]), std::max(a[0], b[0]),
                          std::min(a[1], b[1]), std::max(a[1], b[1])}, int(i));
    }
    auto xy = obstacles.unchecked<2>();
    if (xy.shape(1) != 2) throw py::value_error("Expected XY obstacle coordinates");
    for (py::ssize_t i = 0; i < xy.shape(0); ++i) g.obstacles.push_back({xy(i, 0), xy(i, 1)});
    return g;
}

class Random {
    py::object draw, bits;

public:
    explicit Random(py::object rng) : draw(rng.attr("random")), bits(rng.attr("getrandbits")) {}

    double unit() {
        auto result = py::reinterpret_steal<py::object>(PyObject_CallNoArgs(draw.ptr()));
        if (!result) throw py::error_already_set();
        return result.cast<double>();
    }

    double uniform(double low, double high) { return low + (high - low) * unit(); }

    int below(int n) {
        // Match random._randbelow_with_getrandbits, including its draw for n == 1.
        int k = 32 - __builtin_clz(static_cast<unsigned>(n));
        int value;
        py::int_ width(k);
        do {
            auto result = py::reinterpret_steal<py::object>(PyObject_CallOneArg(bits.ptr(), width.ptr()));
            if (!result) throw py::error_already_set();
            value = int(PyLong_AsLong(result.ptr()));
            if (value < 0) throw py::error_already_set();
        } while (value >= n);
        return value;
    }

    std::vector<int> permutation(int n) {
        // Backwards storage of random.sample(range(n), n), in the same draw order.
        std::vector<int> indices(n);
        std::iota(indices.begin(), indices.end(), 0);
        int end = n;
        while (end) {
            // CPython packs successive MT19937 words least-significant first.
            // Every remaining choice consumes at least one word, so this batch
            // never advances the RNG past the end of the original sample().
            int count = std::min(end, 4096);
            py::bytes block = bits(32 * count).attr("to_bytes")(4 * count, "little");
            const auto* p = reinterpret_cast<const uint8_t*>(PyBytes_AS_STRING(block.ptr()));
            for (int i = 0; i < count; ++i, p += 4) {
                uint32_t word = uint32_t(p[0]) | uint32_t(p[1]) << 8
                              | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
                int chosen = int(word >> __builtin_clz(static_cast<unsigned>(end)));
                if (chosen < end) std::swap(indices[chosen], indices[--end]);
            }
        }
        return indices;
    }
};

using Profile = std::tuple<double, double, Dimensions, double>;
using Profiles = std::pair<std::vector<Profile>, std::vector<double>>;
using SizeRanges = std::array<Point, 3>;

static std::vector<int> choose_profiles(Random& rng, const Profiles& profiles, int count) {
    std::vector<double> weights;
    double total = 0;
    if (profiles.first.size() != profiles.second.size()) throw py::value_error("Vehicle profile/weight count mismatch");
    for (double weight : profiles.second) {
        total += weight;
        weights.push_back(total);
    }
    if (count && (weights.empty() || total <= 0 || !std::isfinite(total)))
        throw py::value_error("No weighted vehicle profiles");
    std::vector<int> selected(count);
    for (int& i : selected) {
        i = std::upper_bound(weights.begin(), weights.end() - 1, rng.unit()*total) - weights.begin();
    }
    return selected;
}

static Dimensions vary(Random& rng, Dimensions dims, double variation) {
    for (double& value : dims) value *= 1 + rng.uniform(-variation, variation);
    return dims;
}

template<typename T>
static T* allocate(size_t count, bool zero = false) {
    auto* data = static_cast<T*>(zero ? std::calloc(count, sizeof(T)) : std::malloc(count * sizeof(T)));
    if (!data) throw std::bad_alloc();
    return data;
}

// Every channel is independently freeable by drive.h, including after a partial build.
class Actors {
    int count;
public:
    Entity* data;
    explicit Actors(int count) : count(count), data(allocate<Entity>(std::max(1, count), true)) {}
    Actors(const Actors&) = delete;
    ~Actors() {
        if (!data) return;
        for (int i = 0; i < count; ++i) free_entity_channels(data + i);
        std::free(data);
    }
};

template<typename T>
static T* scalar(T value) {
    T* ptr = allocate<T>(1);
    *ptr = value;
    return ptr;
}

static void set_dimensions(Entity& e, const Dimensions& dims) {
    e.width = dims[0];
    e.length = dims[1];
    e.height = dims[2];
}

static void single_pose(Entity& e, const Pose& pose, const Dimensions& dims, double speed, bool expert) {
    double heading = pose.heading + pi;
    e.type = 1;
    e.array_size = 1;
    e.traj_valid = scalar(1);
    e.traj_x = scalar(float(-pose.x));
    e.traj_y = scalar(float(-pose.y));
    e.traj_z = scalar(0.f);
    e.traj_heading = scalar(float(heading));
    e.traj_vx = scalar(expert ? 0.f : float(std::cos(heading)*speed));
    e.traj_vy = scalar(expert ? 0.f : float(std::sin(heading)*speed));
    e.traj_vz = scalar(0.f);
    e.mark_as_expert = expert;
    set_dimensions(e, dims);
}

static std::optional<Pose> driving_pose(const Geometry& g, const Occupancy& occupied, Random& rng,
                                        const Pose& center, const Dimensions& dims, bool parked) {
    std::array<double, 13> offsets{};  // Last attempt is on the centerline.
    for (int i = 0; i < 12; ++i) offsets[i] = rng.uniform(-1.5, parked ? 0.0 : 1.5);
    for (double offset : offsets) {
        Box sweep{center.lateral(offset/2), (dims[0] + std::abs(offset))/2 + g.rules.clearance,
                  dims[1]/2 + g.rules.clearance};
        Pose pose = center.lateral(offset);
        if (!g.border_collision(sweep) && !occupied.collides(pose, dims)) return pose;
    }
    return std::nullopt;
}

static void sample_goals(std::vector<Point>& goals, const Geometry& g, Random& rng,
                         const Spawn& spawn, double speed_limit, int count) {
    int lane_id = spawn.lane;
    double offset = spawn.offset;
    goals.clear();
    for (int i = 0; i < count; ++i) {
        double distance = speed_limit * rng.uniform(3, 9);
        for (;;) {
            const Lane& lane = g.lanes[lane_id];
            double remaining = lane.length - offset;
            if (remaining > distance) {
                offset += distance;
                goals.push_back(lane.point_at(offset));
                break;
            }
            if (lane.following.empty()) {
                goals.push_back(lane.point_at(offset + remaining));
                return;
            }
            distance -= remaining;
            lane_id = lane.following[rng.below(int(lane.following.size()))];
            offset = 0;
        }
    }
}

static std::vector<int> place_drivers(Entity* data, const Geometry& g, Occupancy& occupied, Random& rng,
                                      const Profiles& profiles, const std::vector<int>& queue,
                                      int count, int goal_count) {
    auto selected = choose_profiles(rng, profiles, count);
    std::vector<Dimensions> sizes;
    for (int i : selected) {
        sizes.push_back(vary(rng, std::get<2>(profiles.first[i]), 0.1));
    }
    int i = 0;
    std::vector<Point> goals;
    for (int index : queue) {
        if (i == count) break;
        const Spawn& spawn = g.spawns[index];
        bool parked = rng.unit() < 0.05;
        auto pose = driving_pose(g, occupied, rng, spawn.pose, sizes[i], parked);
        if (!pose) continue;
        double limit = std::min(g.lanes[spawn.lane].speed, std::get<1>(profiles.first[selected[i]])/3.6);
        double speed = parked ? 0 : limit*rng.uniform(0.2, 1.0);
        sample_goals(goals, g, rng, spawn, limit, goal_count);
        double dx = pose->x - goals[0][0], dy = pose->y - goals[0][1];
        if (dx*dx + dy*dy < 2.1*2.1) continue;
        Entity& e = data[i];
        single_pose(e, *pose, sizes[i], speed, false);
        e.goal_position_x = -goals[0][0];
        e.goal_position_y = -goals[0][1];
        e.multi_goal_count = int(goals.size());
        e.random_goal_stops_enabled = 1;
        e.multi_goal_position_x = allocate<float>(goals.size());
        e.multi_goal_position_y = allocate<float>(goals.size());
        e.multi_goal_position_z = allocate<float>(goals.size(), true);
        for (size_t j = 0; j < goals.size(); ++j) {
            e.multi_goal_position_x[j] = -goals[j][0];
            e.multi_goal_position_y[j] = -goals[j][1];
        }
        occupied.place(*pose, sizes[i]);
        ++i;
    }
    if (i != count) throw std::runtime_error("Ran out of spawn positions after placing " + std::to_string(i)
                                             + " of " + std::to_string(count) + " vehicles");
    return selected;
}

static void place_parked(Entity* data, const Geometry& g, Occupancy& occupied, Random& rng,
                         const Profiles& profiles, const std::vector<int>& queue, int count) {
    auto selected = choose_profiles(rng, profiles, count);
    size_t next = 0;
    for (int i = 0; i < count; ++i) {
        Dimensions dims = vary(rng, std::get<2>(profiles.first[selected[i]]), 0.2);
        for (;;) {
            if (next == queue.size()) throw std::runtime_error("Ran out of parking positions after placing "
                                                                + std::to_string(i) + " of " + std::to_string(count));
            const Parking& p = g.parking[queue[next++]];
            double low = p.border_max + g.rules.parking_overhang - dims[0]/2 + 0.001;
            double high = p.border_min + g.rules.parking_gap + dims[0]/2 - 0.001;
            if (dims[1] > g.rules.parking_max_length || low > high) continue;
            double offset = rng.uniform(low, high) * p.sign;
            Pose pose = p.pose.lateral(offset);
            Box sweep{p.pose.lateral(offset/2), (dims[0] + std::abs(offset))/2, dims[1]/2};
            if (g.border_collision(sweep, &p) || occupied.collides(pose, dims)) continue;
            single_pose(data[i], pose, dims, 0, true);
            occupied.place(pose, dims);
            break;
        }
    }
}

template<typename T>
using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

static float* copy_channel(const float* src, size_t size) {
    float* dst = allocate<float>(size);
    std::memcpy(dst, src, size*sizeof(float));
    return dst;
}

static Dimensions pedestrian_dimensions(Random& rng, const SizeRanges& ranges) {
    Dimensions dims;
    for (int k = 0; k < 3; ++k) dims[k] = rng.uniform(ranges[k][0], ranges[k][1]);
    return dims;
}

static void place_waiting_pedestrians(Entity* data, const Geometry& g, Occupancy& occupied, Random& rng,
                                      int count, const SizeRanges& sizes) {
    if (!count) return;
    int placed = 0;
    // Keep a walker's draw when a candidate is blocked so collisions don't bias the setback distribution.
    std::vector<double> setbacks(count);
    for (double& setback : setbacks) setback = rng.uniform(g.rules.waiting_setback[0], g.rules.waiting_setback[1]);
    for (int area : rng.permutation(int(g.crosswalk_spawns.size()))) {
        const auto& poses = g.crosswalk_spawns[area];
        Dimensions dims = pedestrian_dimensions(rng, sizes);
        for (int index : rng.permutation(int(poses.size()))) {
            Pose pose = poses[index];
            pose.x -= setbacks[placed] * pose.cos_h;
            pose.y -= setbacks[placed] * pose.sin_h;
            if (occupied.collides(pose, dims) || g.border_collision({pose, dims[0]/2, dims[1]/2})) continue;
            Entity& e = data[placed++];
            single_pose(e, pose, dims, 0, true);
            e.goal_position_x = e.traj_x[0];
            e.goal_position_y = e.traj_y[0];
            occupied.place(pose, dims);
            if (placed == count) return;
            break;  // At most one waiting walker per crosswalk.
        }
    }
    throw std::runtime_error("Only found " + std::to_string(placed) + " of " + std::to_string(count)
                             + " distinct crosswalks for waiting pedestrians");
}

static void place_pedestrians(Entity* data, const Geometry& g, Occupancy& occupied, Random& rng,
                              py::object pool, int count, int scooters, const std::array<SizeRanges, 2>& sizes) {
    if (!count) return;
    auto sequences = pool.attr("sequences").cast<Array<float>>();
    auto lengths = pool.attr("lengths").cast<Array<uint16_t>>();
    auto goals = pool.attr("goals").cast<Array<double>>();
    auto corridors = pool.attr("corridors").cast<Array<int64_t>>();
    auto kinds = pool.attr("kinds").cast<Array<uint8_t>>();
    auto xy = goals.unchecked<2>();
    auto rows = sequences.unchecked<3>();
    int n = pool.attr("size").cast<int>();
    if (n < 1 || rows.shape(0) != n || rows.shape(1) != 5 || rows.shape(2) < 2
        || xy.shape(0) != n || xy.shape(1) != 2 || lengths.size() != n || corridors.size() != n || kinds.size() != n)
        throw py::value_error("Inconsistent pedestrian trajectory pool");
    int remaining[] = {count - scooters, scooters};
    std::unordered_map<int64_t, int> corridor_counts;
    auto indices = rng.permutation(n);
    int i = 0;
    for (auto it = indices.rbegin(); it != indices.rend(); ++it) {
        int j = *it, kind = kinds.data()[j];
        if (kind > 1) throw py::value_error("Invalid pedestrian kind");
        if (!remaining[kind]) continue;
        int& in_corridor = corridor_counts[corridors.data()[j]];
        if (in_corridor >= g.rules.pedestrians_per_route) continue;
        Dimensions dims = pedestrian_dimensions(rng, sizes[kind]);
        Pose pose(-double(rows(j, 0, 0)), -double(rows(j, 1, 0)), double(rows(j, 4, 0)) - pi);
        if (occupied.collides(pose, dims)) continue;
        occupied.place(pose, dims);
        ++in_corridor;
        --remaining[kind];
        Entity& e = data[i++];
        int steps = lengths.data()[j];
        if (steps < 2 || steps > rows.shape(2)) throw py::value_error("Invalid pedestrian trajectory length");
        e.type = 1;
        e.array_size = steps;
        e.traj_valid = allocate<int>(steps);
        std::fill_n(e.traj_valid, steps, 1);
        e.traj_x = copy_channel(&rows(j, 0, 0), steps);
        e.traj_y = copy_channel(&rows(j, 1, 0), steps);
        e.traj_z = allocate<float>(steps, true);
        e.traj_heading = copy_channel(&rows(j, 4, 0), steps);
        e.traj_vx = copy_channel(&rows(j, 2, 0), steps);
        e.traj_vy = copy_channel(&rows(j, 3, 0), steps);
        e.traj_vz = allocate<float>(steps, true);
        set_dimensions(e, dims);
        e.goal_position_x = -xy(j, 0);
        e.goal_position_y = -xy(j, 1);
        e.mark_as_expert = 1;
        if (i == count) return;
    }
    throw std::runtime_error("Only found " + std::to_string(i) + " of " + std::to_string(count)
                             + " collision-free pedestrian/scooter starts");
}

static void place_obstacles(Entity* data, const Geometry& g, Occupancy& occupied, Random& rng, int count) {
    if (!count) return;
    int remaining = int(g.obstacles.size());
    std::vector<int> indices(remaining);
    std::iota(indices.begin(), indices.end(), 0);
    for (int i = 0; i < count; ++i) {
        Dimensions dims;
        do {
            dims[0] = float(rng.uniform(0.2, 0.6));
            dims[1] = float(rng.uniform(0.2, 0.6));
        } while (dims[0] * dims[1] > g.rules.obstacle_max_area);
        dims[2] = rng.uniform(0.05, 0.8);
        for (;;) {
            if (!remaining) throw std::runtime_error("Ran out of collision-free obstacle spawns");
            int slot = rng.below(remaining);
            Point xy = g.obstacles[indices[slot]];
            indices[slot] = indices[--remaining];
            Pose pose(xy[0], xy[1], rng.uniform(-pi, pi));
            if (g.border_collision({pose, dims[0]/2, dims[1]/2}) || occupied.collides(pose, dims)) continue;
            Entity& e = data[i];
            single_pose(e, pose, dims, 0, true);
            e.goal_position_x = e.traj_x[0];
            e.goal_position_y = e.traj_y[0];
            occupied.place(pose, dims);
            break;
        }
    }
}

template <size_t N>
static void sample_action_shifts(float (&shifts)[N], const float (&values)[N], Random& rng) {
    for (size_t i = 0; i < N; ++i)
        shifts[i] = values[i] == 0.0f ? 0.0f : values[i] * rng.uniform(-0.1, 0.1);
}

static void sample_parameters(Entity& e, const Profile& profile, Random& rng) {
    e.max_speed = std::get<1>(profile) * (1 + rng.uniform(-0.1, 0.1)) / 3.6;
    e.reverse_enabled = rng.unit() < std::get<3>(profile);
    e.lane_center_reward_coefficient = rng.unit() < 0.5 ? rng.uniform(5e-5, 5e-4) : rng.uniform(5e-4, 5e-3);
    e.comfort_reward_coefficient = rng.uniform(0, 1e-2);
    e.lane_align_reward_coefficient = rng.unit() < 0.5 ? rng.uniform(5e-5, 5e-3) : rng.uniform(5e-3, 5e-2);
    e.collision_reward_coefficient = rng.uniform(0.2, 1.0);
    e.safety_reward_coefficient = rng.unit();
    e.offroad_reward_coefficient = rng.unit();
    e.stop_line_reward_coefficient = rng.unit();
    e.priority_violation_reward_coefficient = rng.uniform(0.2, 1.0);
    e.speed_limit_coefficient = rng.uniform(0, 2e-3);
    e.lane_center_bias = rng.uniform(-0.3, 0.3);
    e.goal_radius = rng.uniform(0.5, 3);
    e.goal_speed = rng.uniform(0, MAX_GOAL_SPEED);
    e.object_detection_distance = rng.uniform(40, 60);
    e.road_edge_detection_distance = rng.uniform(25, 50);
    e.centerline_detection_distance = rng.uniform(40, 50);
    e.dropout_lane = rng.unit() < 0.5 ? 0.0f : 0.25f;
    e.dropout_boundary = rng.unit() < 0.5 ? 0.0f : 0.125f;
    e.observation_errors_enabled = rng.unit() < 0.25;
    e.hide_other_vehicles_fraction = rng.uniform(0.01, 0.04);
    e.friction_coefficient = rng.uniform(0.7, 1.3);
    sample_action_shifts(e.acceleration_shifts, ACCELERATION_VALUES, rng);
    sample_action_shifts(e.steering_shifts, STEERING_VALUES, rng);
    e.wheelbase = rng.uniform(0.55, 0.65) * e.length;
    e.low_steering_rate = 0.018 * rng.uniform(0.8, 1.2);
    e.high_steering_rate = 0.033 * rng.uniform(0.8, 1.2);
    e.low_steering_rate_error = 0.01 * rng.uniform(0.8, 1.2);
    e.high_steering_rate_error = 0.1 * rng.uniform(0.8, 1.2);
    e.steering_jerk = rng.uniform(3.0, 4.0);
    e.acceleration_jerk = rng.uniform(3.0, 5.0);
    e.brake_release_jerk = rng.uniform(8.0, 12.0);
    e.acceleration_overshoot = rng.uniform(0.0, 0.5);
    e.max_control_noise = rng.uniform(0.0, 0.1);
}

static py::tuple generate(const Geometry& g, py::tuple roads, py::object rng_module,
                          int drivers, int parked, int pedestrians, int obstacles, int goals, int scooters,
                          const Profiles& moving_profiles, const Profiles& parked_profiles,
                          py::object pool, const std::array<SizeRanges, 2>& pedestrian_sizes) {
    int64_t total = int64_t(drivers) + parked + pedestrians + obstacles;
    if (drivers < 0 || parked < 0 || pedestrians < 0 || obstacles < 0 || total > MAX_AGENTS)
        throw py::value_error("Generated population must be nonnegative and within native limit of "
                              + std::to_string(MAX_AGENTS) + " actors");
    if (drivers && goals < 1) throw py::value_error("Policy vehicles require at least one goal");
    if (drivers > int(g.spawns.size())) throw std::runtime_error("Requested vehicles exceed available spawn positions");
    if (obstacles > int(g.obstacles.size())) throw py::value_error("Requested obstacles exceed the cached spawn pool");
    if (scooters < 0 || scooters > pedestrians) throw py::value_error("Invalid scooter count");
    Actors actors{int(total)};
    Occupancy occupied(g, int(total));
    Random rng(rng_module);
    auto spawn_queue = rng.permutation(int(g.spawns.size()));
    auto parking_queue = rng.permutation(parked ? int(g.parking.size()) : 0);
    auto selected = place_drivers(actors.data, g, occupied, rng, moving_profiles, spawn_queue, drivers, goals);
    place_parked(actors.data + drivers, g, occupied, rng, parked_profiles, parking_queue, parked);
    int waiting = std::min(g.rules.waiting_pedestrians, pedestrians - scooters);
    Entity* walkers = actors.data + drivers + parked;
    place_waiting_pedestrians(walkers, g, occupied, rng, waiting, pedestrian_sizes[0]);
    place_pedestrians(walkers + waiting, g, occupied, rng, pool, pedestrians - waiting, scooters, pedestrian_sizes);
    place_obstacles(actors.data + drivers + parked + pedestrians, g, occupied, rng, obstacles);
    for (int i = 0; i < drivers; ++i)
        sample_parameters(actors.data[i], moving_profiles.first[selected[i]], rng);
    auto result = py::make_tuple(total, roads[0], reinterpret_cast<uintptr_t>(actors.data), roads[1], roads[2]);
    actors.data = nullptr;  // Caller now owns the actor allocation and every channel.
    return result;
}

} // namespace mapgen

PYBIND11_MODULE(_mapgen, m) {
    py::class_<mapgen::Geometry>(m, "Geometry")
        .def(py::init(&mapgen::read_geometry), py::arg("lanes"), py::arg("spawns"), py::arg("parking"),
             py::arg("borders"), py::arg("obstacles"), py::arg("rules"), py::arg("crosswalk_spawns") = py::tuple())
        .def("generate", &mapgen::generate);
}
