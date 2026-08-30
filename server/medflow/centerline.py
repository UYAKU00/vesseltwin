"""Memory-aware centerline and vascular tree extraction.

The extractor accepts a binary NIfTI mask from either platform input path,
skeletonizes the cropped foreground, collapses junction clusters, traces
branches, assigns physical radii from a distance transform, and emits a rooted
tree suitable for the linear 1D solver.
"""

from __future__ import annotations

import csv
import heapq
import json
import math
from pathlib import Path
from typing import Any, Iterable


NEIGHBOR_OFFSETS = tuple(
    (dz, dy, dx)
    for dz in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dx in (-1, 0, 1)
    if (dz, dy, dx) != (0, 0, 0)
)


def _bbox_from_mask(mask: Any, padding: int = 2) -> tuple[slice, slice, slice]:
    import numpy as np

    projections = (
        np.any(mask, axis=(1, 2)),
        np.any(mask, axis=(0, 2)),
        np.any(mask, axis=(0, 1)),
    )
    slices = []
    for projection, size in zip(projections, mask.shape, strict=True):
        indexes = np.flatnonzero(projection)
        if not len(indexes):
            raise ValueError("vessel mask is empty")
        start = max(0, int(indexes[0]) - padding)
        stop = min(size, int(indexes[-1]) + padding + 1)
        slices.append(slice(start, stop))
    return tuple(slices)  # type: ignore[return-value]


def _linear(coord: tuple[int, int, int], shape: tuple[int, int, int]) -> int:
    z, y, x = coord
    return (z * shape[1] + y) * shape[2] + x


def _coord(value: int, shape: tuple[int, int, int]) -> tuple[int, int, int]:
    z, remainder = divmod(value, shape[1] * shape[2])
    y, x = divmod(remainder, shape[2])
    return int(z), int(y), int(x)


def _physical_points(
    coords_zyx: Iterable[tuple[int, int, int]],
    crop_start_zyx: tuple[int, int, int],
    spacing_xyz: tuple[float, float, float],
    origin_xyz: tuple[float, float, float],
    direction: tuple[float, ...],
) -> list[list[float]]:
    import numpy as np

    coords = np.asarray(list(coords_zyx), dtype=np.float64)
    coords += np.asarray(crop_start_zyx, dtype=np.float64)
    indexes_xyz = coords[:, ::-1]
    scaled = indexes_xyz * np.asarray(spacing_xyz, dtype=np.float64)
    matrix = np.asarray(direction, dtype=np.float64).reshape(3, 3)
    physical = scaled @ matrix.T + np.asarray(origin_xyz, dtype=np.float64)
    return [[round(float(value), 4) for value in point] for point in physical]


def _polyline_length(points: list[list[float]]) -> float:
    return sum(
        math.dist(points[index - 1], points[index])
        for index in range(1, len(points))
    )


def _resample_polyline(
    points: list[list[float]],
    radii: list[float],
    minimum_spacing_mm: float,
) -> tuple[list[list[float]], list[float]]:
    if len(points) <= 2 or minimum_spacing_mm <= 0:
        return points, radii
    keep = [0]
    distance = 0.0
    for index in range(1, len(points) - 1):
        distance += math.dist(points[index - 1], points[index])
        if distance >= minimum_spacing_mm:
            keep.append(index)
            distance = 0.0
    keep.append(len(points) - 1)
    return [points[index] for index in keep], [radii[index] for index in keep]


def _cluster_node_voxels(
    node_values: set[int],
    shape: tuple[int, int, int],
    radius_by_value: dict[int, float],
) -> tuple[dict[int, int], dict[int, int]]:
    value_to_cluster: dict[int, int] = {}
    representative: dict[int, int] = {}
    remaining = set(node_values)
    cluster_id = 0
    while remaining:
        seed = remaining.pop()
        stack = [seed]
        members = [seed]
        value_to_cluster[seed] = cluster_id
        while stack:
            current = stack.pop()
            z, y, x = _coord(current, shape)
            for dz, dy, dx in NEIGHBOR_OFFSETS:
                neighbor_coord = (z + dz, y + dy, x + dx)
                if min(neighbor_coord) < 0:
                    continue
                nz, ny, nx = neighbor_coord
                if nz >= shape[0] or ny >= shape[1] or nx >= shape[2]:
                    continue
                neighbor = _linear(neighbor_coord, shape)
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    value_to_cluster[neighbor] = cluster_id
                    members.append(neighbor)
                    stack.append(neighbor)
        representative[cluster_id] = max(
            members,
            key=lambda value: radius_by_value.get(value, 0.0),
        )
        cluster_id += 1
    return value_to_cluster, representative


def _trace_graph(
    skeleton: Any,
    radius: Any,
) -> tuple[list[dict[str, Any]], dict[int, tuple[int, int, int]], dict[int, float]]:
    import numpy as np

    shape = tuple(int(value) for value in skeleton.shape)
    coords = np.argwhere(skeleton)
    values = {
        _linear((int(z), int(y), int(x)), shape)
        for z, y, x in coords
    }
    if not values:
        raise ValueError("skeleton is empty")

    adjacency: dict[int, list[int]] = {}
    radius_by_value: dict[int, float] = {}
    for value in values:
        z, y, x = _coord(value, shape)
        radius_by_value[value] = float(radius[z, y, x])
        neighbors = []
        for dz, dy, dx in NEIGHBOR_OFFSETS:
            neighbor_coord = (z + dz, y + dy, x + dx)
            if min(neighbor_coord) < 0:
                continue
            nz, ny, nx = neighbor_coord
            if nz >= shape[0] or ny >= shape[1] or nx >= shape[2]:
                continue
            neighbor = _linear(neighbor_coord, shape)
            if neighbor in values:
                neighbors.append(neighbor)
        adjacency[value] = neighbors

    node_values = {
        value for value, neighbors in adjacency.items()
        if len(neighbors) != 2
    }
    if not node_values:
        node_values.add(max(values, key=radius_by_value.get))

    value_to_cluster, representative = _cluster_node_voxels(
        node_values,
        shape,
        radius_by_value,
    )
    cluster_coords = {
        cluster: _coord(value, shape)
        for cluster, value in representative.items()
    }
    cluster_radii = {
        cluster: radius_by_value[value]
        for cluster, value in representative.items()
    }

    visited_pairs: set[tuple[int, int]] = set()
    branches: list[dict[str, Any]] = []
    for start_value, start_cluster in value_to_cluster.items():
        for first in adjacency[start_value]:
            if value_to_cluster.get(first) == start_cluster:
                continue
            pair = (min(start_value, first), max(start_value, first))
            if pair in visited_pairs:
                continue
            visited_pairs.add(pair)
            path = [representative[start_cluster], first]
            previous = start_value
            current = first
            end_cluster: int | None = None
            while True:
                if current in value_to_cluster:
                    end_cluster = value_to_cluster[current]
                    path[-1] = representative[end_cluster]
                    break
                candidates = [
                    item for item in adjacency[current]
                    if item != previous
                ]
                if not candidates:
                    break
                next_value = next(
                    (
                        item for item in candidates
                        if (min(current, item), max(current, item))
                        not in visited_pairs
                    ),
                    candidates[0],
                )
                visited_pairs.add(
                    (min(current, next_value), max(current, next_value))
                )
                previous, current = current, next_value
                path.append(current)
            if end_cluster is None or end_cluster == start_cluster:
                continue
            branches.append({
                "start_node": start_cluster,
                "end_node": end_cluster,
                "voxel_path": [_coord(value, shape) for value in path],
                "radii_mm": [radius_by_value.get(value, 0.0) for value in path],
            })
    return branches, cluster_coords, cluster_radii


def _root_tree(
    nodes: list[dict[str, Any]],
    branches: list[dict[str, Any]],
) -> tuple[int, list[dict[str, Any]], list[int]]:
    node_radius = {int(node["id"]): float(node["radius_mm"]) for node in nodes}
    root = max(node_radius, key=node_radius.get)
    incident: dict[int, list[int]] = {node_id: [] for node_id in node_radius}
    for index, branch in enumerate(branches):
        incident[int(branch["start_node"])].append(index)
        incident[int(branch["end_node"])].append(index)

    visited_nodes = {root}
    visited_edges: set[int] = set()
    heap: list[tuple[float, int, int]] = []
    for edge_index in incident[root]:
        heapq.heappush(
            heap,
            (-float(branches[edge_index]["mean_radius_mm"]), edge_index, root),
        )
    ordered: list[dict[str, Any]] = []
    dropped_cycles: list[int] = []
    while heap:
        _, edge_index, from_node = heapq.heappop(heap)
        if edge_index in visited_edges:
            continue
        visited_edges.add(edge_index)
        branch = dict(branches[edge_index])
        start = int(branch["start_node"])
        end = int(branch["end_node"])
        to_node = end if start == from_node else start
        if to_node in visited_nodes:
            dropped_cycles.append(edge_index)
            continue
        if start != from_node:
            branch["start_node"], branch["end_node"] = end, start
            branch["points_lps_mm"] = list(reversed(branch["points_lps_mm"]))
            branch["radii_mm"] = list(reversed(branch["radii_mm"]))
        branch["parent_node"] = from_node
        branch["child_node"] = to_node
        ordered.append(branch)
        visited_nodes.add(to_node)
        for child_edge in incident[to_node]:
            if child_edge not in visited_edges:
                heapq.heappush(
                    heap,
                    (
                        -float(branches[child_edge]["mean_radius_mm"]),
                        child_edge,
                        to_node,
                    ),
                )
    return root, ordered, dropped_cycles


def _classify_terminals(
    nodes: list[dict[str, Any]],
    branches: list[dict[str, Any]],
    root_node: int,
) -> dict[int, str]:
    parent_nodes = {int(branch["start_node"]) for branch in branches}
    child_nodes = {int(branch["end_node"]) for branch in branches}
    terminals = sorted(child_nodes - parent_nodes - {root_node})
    if not terminals:
        return {}
    node_by_id = {int(node["id"]): node for node in nodes}
    all_points = [node["point_lps_mm"] for node in nodes]
    xs = [float(point[0]) for point in all_points]
    zs = [float(point[2]) for point in all_points]
    x_mid = (min(xs) + max(xs)) / 2
    x_span = max(max(xs) - min(xs), 1.0)
    z_min, z_max = min(zs), max(zs)
    z_span = max(z_max - z_min, 1.0)
    labels: dict[int, str] = {}
    for node_id in terminals:
        x, _, z = [float(value) for value in node_by_id[node_id]["point_lps_mm"]]
        z_fraction = (z - z_min) / z_span
        lateral = abs(x - x_mid) / x_span
        side = "left" if x >= x_mid else "right"
        if z_fraction < 0.34:
            label = f"{side}_leg"
        elif z_fraction > 0.82:
            label = "head_neck"
        elif lateral > 0.27 and z_fraction > 0.40:
            label = f"{side}_arm"
        else:
            label = "visceral_or_other"
        labels[node_id] = label
    return labels


def _write_vtk(path: Path, branches: list[dict[str, Any]]) -> None:
    points: list[list[float]] = []
    lines: list[list[int]] = []
    radii: list[float] = []
    for branch in branches:
        line = []
        for point, radius in zip(
            branch["points_lps_mm"],
            branch["radii_mm"],
            strict=True,
        ):
            line.append(len(points))
            points.append(point)
            radii.append(float(radius))
        lines.append(line)
    with path.open("w", encoding="utf-8") as stream:
        stream.write("# vtk DataFile Version 3.0\nVesselTwin centerline\nASCII\nDATASET POLYDATA\n")
        stream.write(f"POINTS {len(points)} float\n")
        for point in points:
            stream.write(" ".join(str(value) for value in point) + "\n")
        stream.write(f"LINES {len(lines)} {sum(len(line) + 1 for line in lines)}\n")
        for line in lines:
            stream.write(f"{len(line)} " + " ".join(map(str, line)) + "\n")
        stream.write(f"POINT_DATA {len(points)}\nSCALARS radius_mm float 1\nLOOKUP_TABLE default\n")
        for radius in radii:
            stream.write(f"{radius:.5f}\n")


def extract_centerline(
    mask_path: str | Path,
    output_dir: str | Path,
    *,
    minimum_branch_length_mm: float = 4.0,
    centerline_point_spacing_mm: float = 1.5,
) -> dict[str, Any]:
    import numpy as np
    import SimpleITK as sitk
    from scipy import ndimage
    from skimage.morphology import skeletonize

    mask_path = Path(mask_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image = sitk.ReadImage(str(mask_path))
    if image.GetDimension() != 3:
        raise ValueError("mask must be a 3D NIfTI image")
    mask = sitk.GetArrayFromImage(image) > 0
    slices = _bbox_from_mask(mask)
    crop = mask[slices]
    spacing_xyz = tuple(float(value) for value in image.GetSpacing())
    spacing_zyx = spacing_xyz[::-1]

    radius = ndimage.distance_transform_edt(
        crop,
        sampling=spacing_zyx,
    ).astype(np.float32)
    skeleton = skeletonize(crop).astype(bool)
    raw_branches, cluster_coords, cluster_radii = _trace_graph(
        skeleton,
        radius,
    )
    crop_start = tuple(int(item.start or 0) for item in slices)
    physical_nodes = _physical_points(
        cluster_coords.values(),
        crop_start,
        spacing_xyz,
        tuple(float(value) for value in image.GetOrigin()),
        tuple(float(value) for value in image.GetDirection()),
    )
    nodes = [
        {
            "id": cluster_id,
            "point_lps_mm": point,
            "radius_mm": round(float(cluster_radii[cluster_id]), 4),
        }
        for cluster_id, point in zip(
            cluster_coords,
            physical_nodes,
            strict=True,
        )
    ]

    branches = []
    for branch_id, raw in enumerate(raw_branches):
        points = _physical_points(
            raw["voxel_path"],
            crop_start,
            spacing_xyz,
            tuple(float(value) for value in image.GetOrigin()),
            tuple(float(value) for value in image.GetDirection()),
        )
        radii = [round(float(value), 4) for value in raw["radii_mm"]]
        points, radii = _resample_polyline(
            points,
            radii,
            centerline_point_spacing_mm,
        )
        length = _polyline_length(points)
        if length < minimum_branch_length_mm:
            continue
        branches.append({
            "id": branch_id,
            "start_node": int(raw["start_node"]),
            "end_node": int(raw["end_node"]),
            "length_mm": round(length, 4),
            "mean_radius_mm": round(float(np.mean(radii)), 4),
            "proximal_radius_mm": radii[0],
            "distal_radius_mm": radii[-1],
            "points_lps_mm": points,
            "radii_mm": radii,
        })
    if not branches:
        raise RuntimeError("no centerline branches survived length filtering")

    root_node, tree_branches, dropped_cycles = _root_tree(nodes, branches)
    terminal_labels = _classify_terminals(nodes, tree_branches, root_node)
    for node in nodes:
        node["terminal_group"] = terminal_labels.get(int(node["id"]))

    used_nodes = {
        int(branch["start_node"]) for branch in tree_branches
    } | {
        int(branch["end_node"]) for branch in tree_branches
    }
    nodes = [node for node in nodes if int(node["id"]) in used_nodes]
    result = {
        "format_version": 1,
        "coordinate_system": "LPS_mm",
        "source_mask": mask_path.name,
        "root_node": int(root_node),
        "nodes": nodes,
        "branches": tree_branches,
        "terminal_labels": {
            str(key): value for key, value in terminal_labels.items()
        },
        "quality": {
            "mask_voxels": int(np.count_nonzero(mask)),
            "skeleton_voxels": int(np.count_nonzero(skeleton)),
            "tree_nodes": len(nodes),
            "tree_branches": len(tree_branches),
            "cycles_removed": len(dropped_cycles),
            "minimum_branch_length_mm": minimum_branch_length_mm,
        },
        "warnings": [
            "Automatic terminal labels require anatomical review.",
            "Automatic centerlines must be inspected before scientific simulation.",
        ],
    }
    json_path = output_dir / "centerline_network.json"
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_vtk(output_dir / "centerline.vtk", tree_branches)
    with (output_dir / "centerline_branches.csv").open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "id", "start_node", "end_node", "length_mm",
                "mean_radius_mm", "proximal_radius_mm", "distal_radius_mm",
            ],
        )
        writer.writeheader()
        for branch in tree_branches:
            writer.writerow({
                key: branch[key] for key in writer.fieldnames
            })
    return result
