"""Compile Tartu stop bars and directed lanelet approaches for the native simulator."""
import argparse
from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path

import numpy as np
from lanelet2.io import Origin, load
from lanelet2.projection import UtmProjector
from scipy.cluster.hierarchy import fclusterdata
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.ops import substring, unary_union
from shapely.strtree import STRtree


INTERSECTION_PADDING_M = 4.0
YIELDS = {'yield_manual', 'yield', 'yield_stop'}


def line(points):
    return LineString([(-point.x, -point.y) for point in points])


def vector(path, station):
    before = path.interpolate(max(0, station - 1))
    after = path.interpolate(min(path.length, station + 1))
    delta = np.array([after.x - before.x, after.y - before.y])
    return delta / max(np.linalg.norm(delta), 1.e-9)


def points(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == 'Point':
        return [geometry]
    if hasattr(geometry, 'geoms'):
        return [point for part in geometry.geoms for point in points(part)]
    return [Point(geometry.coords[0]), Point(geometry.coords[-1])]


def bar_role(bar):
    kind = bar.attributes['subtype']
    return 2 if kind == 'yield_right' else 1 if kind in YIELDS else 0


def roundabouts(lanes, paths, following, bars, lines):
    bar_tree = STRtree(lines)
    rings = []
    for first, path in enumerate(paths):
        pending = [([first], path.length)]
        while pending:
            chain, length = pending.pop()
            for dest in following[chain[-1]]:
                if dest != first:
                    if dest > first and dest not in chain and length + paths[dest].length < 265:
                        pending.append((chain + [dest], length + paths[dest].length))
                    continue
                if length < 15:
                    continue
                coords = [xy for lane in chain for xy in paths[lane].coords]
                if len(coords) < 4:
                    continue
                polygon = Polygon(coords)
                if (not polygon.is_valid or not polygon.exterior.is_ccw or
                        4 * math.pi * polygon.area / length ** 2 < .94):
                    continue
                ring = polygon.exterior
                near = bar_tree.query(ring, predicate='dwithin', distance=11)
                if any(dict(bars[index].attributes)['subtype'] in YIELDS | {'yield_right'}
                       and lines[index].crosses(ring) for index in near):
                    continue
                members = {int(index) for index in near if dict(bars[index].attributes)['subtype'] in YIELDS}
                if len(members) >= 2:
                    surface = unary_union([Polygon([(-p.x, -p.y) for p in lanes[i].polygon2d()]) for i in chain])
                    rings.append((ring, members, surface))
    return rings


def build(world):
    lanes = sorted((lane for lane in world.laneletLayer
                    if dict(lane.attributes).get('subtype') == 'road'), key=lambda lane: lane.id)
    paths = [line(lane.centerline) for lane in lanes]
    tree = STRtree(paths)
    entries = [(lane.leftBound[0].id, lane.rightBound[0].id) for lane in lanes]
    starts = defaultdict(list)
    for index, entry in enumerate(entries):
        starts[entry].append(index)
    following = [starts[lane.leftBound[-1].id, lane.rightBound[-1].id] for lane in lanes]
    bars = sorted((bar for bar in world.lineStringLayer if dict(bar.attributes).get('type') == 'stop_line'),
                  key=lambda bar: bar.id)
    lines = [line(bar) for bar in bars]
    line_hits = defaultdict(list)
    anchors = []
    incoming = []
    for index, bar in enumerate(lines):
        middle = bar.interpolate(.5, normalized=True)
        candidates = []
        oblique_hits = []
        for lane in tree.query(bar, predicate='intersects'):
            path = paths[lane]
            for point in points(path.intersection(bar)):
                station = path.project(point)
                direction = vector(path, station)
                if abs(direction @ vector(bar, bar.project(point))) > .83:
                    oblique_hits.append((lane, station))
                    continue
                line_hits[lane].append((station, index))
                candidates.append((point.distance(middle), int(lane), station, direction))
        if not candidates:
            lane = tree.nearest(middle)
            station = paths[lane].project(middle)
            line_hits[lane].append((station, index))
            candidates.append((0, int(lane), station, vector(paths[lane], station)))
        # A turn can bend before crossing the same stop bar as its sibling.
        # The ordered boundary nodes identify their common incoming lane.
        for lane, station in oblique_hits:
            if paths[lane].crosses(bar) and any(
                    peer != lane and entries[peer] == entries[lane] and paths[peer].intersects(bar)
                    for _, peer, _, _ in candidates):
                line_hits[lane].append((station, index))
        _, _, _, direction = min(candidates, key=lambda candidate: candidate[:3])
        origin = np.array(middle.coords[0])
        incoming.append((origin, direction))
        ray = LineString([origin, origin + direction * 30])
        crossings = []
        for lane in tree.query(ray, predicate='intersects'):
            for point in points(paths[lane].intersection(ray)):
                distance = ray.project(point)
                if distance > 2 and abs(direction @ vector(paths[lane], paths[lane].project(point))) < .7:
                    crossings.append(distance)
        distance = min(crossings) + 2 if crossings else 7
        anchors.append(origin + direction * distance)

    groups = defaultdict(list)
    for index, label in enumerate(fclusterdata(anchors, 19., criterion='distance', method='complete')):
        groups[label].append(index)

    rings = []
    assigned = set()
    for ring, members, surface in sorted(roundabouts(lanes, paths, following, bars, lines), key=lambda item: -item[0].length):
        members = members - assigned
        if len(members) >= 2:
            rings.append((members, ring, surface))
            assigned.update(members)
    junctions = [(set(members) - assigned, None, None) for members in groups.values() if set(members) - assigned] + rings

    def incoming_gates(polygon, core, members):
        gates = []
        member_set = set(members)
        for lane in sorted(tree.query(polygon.boundary, predicate='intersects')):
            path = paths[lane]
            for point in points(path.intersection(polygon.boundary)):
                station = path.project(point)
                if not polygon.contains(path.interpolate(min(path.length, station + .1))):
                    continue
                pending = [(lane, station, 0.)]
                seen = set()
                hits = []
                reaches_core = False
                while pending:
                    current, start, travelled = pending.pop()
                    if current in seen:
                        continue
                    seen.add(current)
                    current_path = paths[current]
                    for at, bar_index in line_hits[current]:
                        if bar_index in member_set and at >= start - .05:
                            hits.append((travelled + at - start, bar_index))
                    fragment = substring(current_path, start, min(current_path.length, start + 90))
                    if fragment.distance(core) < 3.5:
                        reaches_core = True
                    if travelled < 90 and polygon.covers(Point(current_path.coords[-1])):
                        pending.extend((dest, 0., travelled + current_path.length - start) for dest in following[current])
                if hits or reaches_core:
                    bar_index = min(hits)[1] if hits else -1
                    gates.append((*point.coords[0], *vector(path, station), bar_index))
        represented = {gate[-1] for gate in gates}
        for bar in members:
            if bar in represented:
                continue
            origin, direction = incoming[bar]
            backward = LineString([origin, origin - direction * 200])
            crossing = min(points(backward.intersection(polygon.boundary)), key=backward.project)
            gates.append((*crossing.coords[0], *direction, bar))
        return list(dict.fromkeys(gates))

    areas = []
    for members, ring, surface in sorted(junctions, key=lambda item: min(item[0])):
        members = sorted(members)
        core = MultiPoint([tuple(anchors[index]) for index in members] +
                          [xy for index in members for xy in lines[index].coords]).convex_hull
        if surface is not None:
            core = core.union(surface).convex_hull
        polygon = core.buffer(INTERSECTION_PADDING_M, quad_segs=4)
        gates = incoming_gates(polygon, core, members)
        areas.append((polygon, members, gates, ring, surface))
    return bars, lines, areas


def emit(source, output):
    world = load(str(source), UtmProjector(Origin(58.385345, 26.726272), True, False))
    bars, lines, areas = build(world)
    vertices, gates, shapes, markers, ring_points = [], [], [], [], []
    loops, loop_points = [], []
    for area, (polygon, members, approaches, ring, surface) in enumerate(areas):
        coords = list(polygon.exterior.coords)[:-1]
        ring_coords = list(ring.simplify(.25).coords) if ring is not None else []
        first_loop = len(loops)
        if surface is not None:
            for part in ([surface] if surface.geom_type == 'Polygon' else surface.geoms):
                for contour in (part.exterior, *part.interiors):
                    points_xy = list(contour.coords)[:-1]
                    loops.append((len(loop_points), len(points_xy)))
                    loop_points.extend(points_xy)
        shapes.append((len(vertices), len(coords), len(gates), len(approaches), *polygon.bounds,
                       len(ring_points), len(ring_coords), first_loop, len(loops) - first_loop))
        gates.extend(approaches)
        ring_points.extend(ring_coords)
        vertices.extend(coords)
        markers.extend((index, area) for index in members)
    assert sorted(index for index, _ in markers) == list(range(len(bars)))
    rows = []
    for index, area in sorted(markers):
        rows.append((area, bar_role(bars[index]), *lines[index].coords[0], *lines[index].coords[-1], bars[index].id))
    def field(value):
        return f'{value:.5f}f' if isinstance(value, (float, np.floating)) else str(value)
    with output.open('w') as stream:
        print('/* Generated by scripts/build_priority_areas.py; map sha256:',
              hashlib.sha256(source.read_bytes()).hexdigest(), '*/', file=stream)
        for name, data in [('PriorityPoint priority_vertices', vertices), ('PriorityGate priority_gates', gates),
                           ('PriorityShape priority_shapes', shapes), ('PriorityBar priority_bars', rows),
                           ('PriorityPoint priority_rings', ring_points), ('PriorityLoop priority_loops', loops),
                           ('PriorityPoint priority_loop_vertices', loop_points)]:
            print('static const', name + '[] = {', file=stream)
            for row in data:
                print('    {' + ','.join(map(field, row)) + '},', file=stream)
            print('};', file=stream)
        buckets = [set() for _ in range(4096)]
        for area, (polygon, *_) in enumerate(areas):
            xmin, ymin, xmax, ymax = (math.floor(value / 32) for value in polygon.bounds)
            for tile_x in range(xmin, xmax + 1):
                for tile_y in range(ymin, ymax + 1):
                    buckets[(tile_x * 73856093 ^ tile_y * 19349663) & 4095].add(area)
        for name, values in [('offsets', np.cumsum([0] + list(map(len, buckets)))),
                             ('candidates', [area for bucket in buckets for area in sorted(bucket)])]:
            print(f'static const int priority_{name}[] = {{', file=stream)
            for start in range(0, len(values), 24):
                print(','.join(map(str, values[start:start + 24])) + ',', file=stream)
            print('};', file=stream)
    print(f'{len(bars)} bars, {len(areas)} areas ({sum(area[-1] is not None for area in areas)} roundabouts), {len(gates)} incoming gates;',
          Counter(dict(bar.attributes)['subtype'] for bar in bars))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', type=Path, default=Path('tartu_large_processed.osm'))
    parser.add_argument('--output', type=Path, default=Path('pufferlib/ocean/drive/tartu_priority_areas.h'))
    args = parser.parse_args()
    emit(args.map, args.output)
