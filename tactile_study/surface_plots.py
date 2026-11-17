"""Actual G1 surface illustrations and explicitly limited contact-fixture QA.

Gray meshes are unmeasured. Controlled probe coverage is never a task contact
rate, a navigation performance result, or a mounting recommendation.
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np


ATLAS_PARTS = (
    ("head", "Head"), ("torso", "Torso / upper back"), ("pelvis", "Pelvis"),
    ("shoulder", "Shoulder"), ("upper_arm", "Upper arm"),
    ("forearm", "Forearm / elbow-containing link"), ("wrist", "Wrist"),
    ("hand", "Hand"), ("hip", "Hip joints"), ("thigh", "Thigh"),
    ("shin", "Shin / knee-containing link"), ("ankle", "Ankle"), ("foot", "Foot"),
)


def _visual_triangles(model, data, part):
    """Read actual compiler-frame vertices and apply the matching geom transform."""
    from .sim import collision_inventory

    items = [item for item in collision_inventory(model)
             if item["body_part"] == part and item["side"] in ("left", "none")
             and not item["collision_enabled"] and item["mesh_name"]]
    triangles = []
    source_names = []
    for item in items:
        gid = item["geom_id"]
        mesh_id = int(model.geom_dataid[gid])
        vertex_start = int(model.mesh_vertadr[mesh_id])
        face_start = int(model.mesh_faceadr[mesh_id])
        vertices = np.asarray(model.mesh_vert[
            vertex_start:vertex_start + int(model.mesh_vertnum[mesh_id])], dtype=float)
        faces = np.asarray(model.mesh_face[
            face_start:face_start + int(model.mesh_facenum[mesh_id])], dtype=int)
        if not len(vertices) or not len(faces):
            continue
        rotation = np.asarray(data.geom_xmat[gid]).reshape(3, 3)
        world_vertices = vertices @ rotation.T + np.asarray(data.geom_xpos[gid])
        triangles.append(world_vertices[faces])
        source_names.append(item["mesh_name"])
    return (np.concatenate(triangles) if triangles else np.empty((0, 3, 3))), source_names


def _equal_view(ax, vertices, padding=1.08):
    lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    center = (lower + upper) / 2
    radius = max(float((upper - lower).max()) / 2 * padding, 0.01)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1))


def body_surface_atlas(model, data, output_path: Path) -> dict:
    """Render thirteen actual visual-mesh groups, with no fabricated heat values.

    Bilateral panels show the left side. Mesh grouping follows sim.region_for;
    it is not anatomical segmentation of the mesh and is not a CAD registration.
    The image is intentionally an unmeasured atlas rather than a claimed heat map.
    """
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(16, 14), facecolor="white")
    fig.suptitle("G1 body surfaces available for tactile mapping", fontsize=22, y=0.975)
    fig.text(0.5, 0.946, "NO TASK DATA  |  Gray means unmeasured, not zero contact", ha="center", fontsize=15, color="#7d2525", weight="bold")
    summary = []
    for index, (part, label) in enumerate(ATLAS_PARTS, start=1):
        ax = fig.add_subplot(4, 4, index, projection="3d")
        triangles, mesh_names = _visual_triangles(model, data, part)
        if len(triangles):
            # Fixed grayscale illumination makes geometry readable. It encodes no data.
            normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            norms = np.linalg.norm(normals, axis=1, keepdims=True)
            normals = normals / np.maximum(norms, 1e-12)
            light = np.array([-0.45, -0.30, 0.84])
            light /= np.linalg.norm(light)
            gray = 0.53 + 0.29 * np.maximum(normals @ light, 0)
            colors = np.column_stack((gray, gray, gray, np.ones(len(gray))))
            collection = Poly3DCollection(triangles, facecolors=colors, edgecolors="none", linewidths=0, rasterized=True)
            ax.add_collection3d(collection)
            _equal_view(ax, triangles.reshape(-1, 3))
            ax.view_init(elev=19, azim=135)
        else:
            ax.text2D(0.5, 0.5, "No separately mapped visual mesh", transform=ax.transAxes, ha="center", wrap=True)
        side = "" if part in ("head", "torso", "pelvis") else " (left)"
        ax.set_title(label + side, fontsize=11, pad=0)
        ax.text2D(0.5, -0.025, "UNMEASURED", transform=ax.transAxes, ha="center", fontsize=9, color="#777777")
        ax.set_axis_off()
        summary.append({"body_part": part, "side": "none" if not side else "left", "visual_meshes": mesh_names,
                        "triangles": len(triangles), "task_contact_data": "missing"})
    notes_ax = fig.add_subplot(4, 4, (14, 16))
    notes_ax.set_axis_off()
    notes_ax.text(0.01, 0.90,
                 "What these panels establish\n\n"
                 "• Actual source-model visual triangles, not generated artwork.\n"
                 "• Left-side meshes shown for bilateral parts; panels have separate scales.\n"
                 "• Shapes retain standing-world orientation (+X forward, +Y left, +Z up).\n"
                 "• Color and shading carry no contact measurements.\n\n"
                 "Elbow and knee surfaces need calibrated sub-link masks: the current model\n"
                 "groups them with forearm and shin links. Torso/front/back also need masks.\n"
                 "Visual meshes are not calibrated physical cap CAD, sensor footprints,\n"
                 "or proof that collision proxies reproduce detailed surface contacts.",
                 va="top", fontsize=12, linespacing=1.5)
    fig.subplots_adjust(top=0.91, bottom=0.035, left=0.025, right=0.975, wspace=0.08, hspace=0.18)
    fig.savefig(output_path, dpi=160, facecolor="white")
    plt.close(fig)
    return {"image": str(output_path), "panels": summary, "task_rollouts": 0,
            "provenance": "actual_compiled_visual_meshes_unmeasured_atlas"}


def _probe_groups(raw_path: Path):
    groups = defaultdict(list)
    with Path(raw_path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("geometry_only") is not True:
                raise ValueError(f"Line {line_number}: this plot accepts controlled geometry-only fixture records")
            if record.get("transform_id") != 0:
                continue
            side = record.get("target_side")
            if side not in ("left", "right"):
                raise ValueError(f"Line {line_number}: target_side must be left or right")
            point = np.asarray(record["point_geom_local_m"], dtype=float)
            if point.shape != (3,) or not np.all(np.isfinite(point)):
                raise ValueError(f"Line {line_number}: invalid geometry-local contact point")
            key = (side, record["target_geom_name"], record["probe_point_id"])
            groups[key].append(point)
    # A solver may emit multiple points. Each prescribed probe contributes once.
    result = {"left": [], "right": []}
    for (side, geom_name, probe_id), points in groups.items():
        result[side].append({"point": np.mean(points, axis=0), "geom_name": geom_name, "probe_id": probe_id})
    return result


def fixture_surface_map(raw_path: Path, output_path: Path, *, radius_m=0.03, half_height_m=0.015) -> dict:
    """Illustrate controlled probe coverage on the native shoulder-roll cylinders.

    The dimensions are the audited native model's cylinder radius/half-height.
    This is geometry-local QA, not a mesh projection or anatomy registration.
    Only transform_id == 0 contributes; transformed copies test invariance.
    """
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib import colors

    if radius_m <= 0 or half_height_m <= 0:
        raise ValueError("Cylinder radius and half-height must be positive")
    grouped = _probe_groups(Path(raw_path))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(13.6, 11), facecolor="white")
    fig.suptitle("Controlled shoulder probes: surface-coordinate QA", fontsize=20, y=0.98)
    fig.text(0.5, 0.947,
             "QA ONLY — no navigation data or recommended mounting location",
             fontsize=14, color="#9b2525", weight="bold", ha="center")
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("#dddddd")
    # The known probe grid lies at multiples of 15 degrees and z = {-0.6h,0,0.6h}.
    # Put these locations inside bins, not on edges where solver roundoff would
    # create spurious left/right differences in this deliberately balanced test.
    theta_edges = np.linspace(-np.pi / 24, 2 * np.pi - np.pi / 24, 25)
    height_edges = np.linspace(-half_height_m, half_height_m, 8)
    measurements = {}
    maximum = 1
    for side, probes in grouped.items():
        points = np.array([probe["point"] for probe in probes]).reshape(-1, 3)
        radial = np.linalg.norm(points[:, :2], axis=1)
        is_cap = (np.abs(points[:, 2]) >= 0.90 * half_height_m) & (radial < 0.90 * radius_m)
        side_points = points[~is_cap]
        angles = np.arctan2(side_points[:, 1], side_points[:, 0])
        angles = (angles - theta_edges[0]) % (2 * np.pi) + theta_edges[0]
        histogram, _, _ = np.histogram2d(angles, side_points[:, 2], bins=(theta_edges, height_edges))
        maximum = max(maximum, int(histogram.max()))
        measurements[side] = {"points": points, "caps": points[is_cap], "histogram": histogram,
                              "unique_probe_positions": len(probes), "endcap_probe_positions": int(is_cap.sum())}
    normalizer = colors.Normalize(vmin=0, vmax=maximum)
    for column, side in enumerate(("left", "right")):
        values = measurements[side]
        ax = fig.add_subplot(2, 2, column + 1, projection="3d", computed_zorder=False)
        theta_mesh, height_mesh = np.meshgrid(theta_edges, height_edges, indexing="ij")
        x = radius_m * np.cos(theta_mesh) * 1000
        y = radius_m * np.sin(theta_mesh) * 1000
        z = height_mesh * 1000
        cell_values = np.ma.masked_equal(values["histogram"], 0)
        facecolors = cmap(normalizer(cell_values))
        ax.plot_surface(x, y, z, facecolors=facecolors, shade=False, linewidth=0.15,
                        edgecolor="#aaaaaa", antialiased=False, zorder=1)
        # Endcaps retain the actual cylinder disk geometry; dots locate cap probes.
        theta_disk = np.linspace(0, 2 * np.pi, 49)
        radius_disk = np.linspace(0, radius_m, 3)
        td, rd = np.meshgrid(theta_disk, radius_disk)
        for sign in (-1, 1):
            ax.plot_surface(rd * np.cos(td) * 1000, rd * np.sin(td) * 1000,
                            np.full_like(rd, sign * half_height_m * 1000),
                            color="#cccccc", shade=False, linewidth=0,
                            zorder=2 if sign > 0 else 0)
        if len(values["caps"]):
            caps = values["caps"][values["caps"][:, 2] > 0] * 1000
            # Solver points are interpenetration midpoints just inside the cap.
            # Project only for display so the true-surface markers are visible.
            caps[:, 2] = np.sign(caps[:, 2]) * half_height_m * 1000 * 1.01
            ax.scatter(caps[:, 0], caps[:, 1], caps[:, 2], color="#9b2525", s=17, depthshade=False, zorder=3)
        if not len(values["points"]):
            ax.text2D(0.5, 0.55, "NO FIXTURE DATA", transform=ax.transAxes, ha="center", color="#777777", weight="bold")
        ax.set_xlabel("geom x (mm)", fontsize=10)
        ax.set_ylabel("geom y (mm)", fontsize=10)
        ax.set_zlabel("geom z (mm)", fontsize=10)
        ax.set_title(f"{side.title()} shoulder-roll collision cylinder\n{values['unique_probe_positions']} prescribed probe positions", fontsize=12)
        ax.set_box_aspect((2 * radius_m, 2 * radius_m, 2 * half_height_m))
        ax.set_xlim(-radius_m * 1100, radius_m * 1100)
        ax.set_ylim(-radius_m * 1100, radius_m * 1100)
        ax.set_zlim(-half_height_m * 1250, half_height_m * 1250)
        ax.view_init(elev=24, azim=40)

        flat = fig.add_subplot(2, 2, column + 3)
        image = flat.pcolormesh(np.degrees(theta_edges), height_edges * 1000,
                               cell_values.T, cmap=cmap, norm=normalizer, shading="flat")
        flat.set_xlabel("Geometry-local angle, degrees (wrapped about +x)")
        flat.set_ylabel("Geometry-local z (mm)")
        flat.set_title(f"{side.title()} lateral surface, unwrapped\nExcluded endcap probes (both ends): {values['endcap_probe_positions']}", fontsize=12)
        flat.set_xticks([0, 90, 180, 270])
        flat.set_facecolor("#dddddd")
        if not len(values["points"]):
            flat.text(0.5, 0.5, "NO FIXTURE DATA", transform=flat.transAxes, ha="center", color="#555555", weight="bold")
    color_ax = fig.add_axes((0.87, 0.12, 0.018, 0.29))
    colorbar = fig.colorbar(image, cax=color_ax)
    colorbar.set_label("Unique prescribed probe positions per bin", fontsize=10)
    colorbar.set_ticks(list(range(maximum + 1)))
    fig.text(0.5, 0.038,
             "Gray = no prescribed probe in that bin, not zero task contact. Only transform 0 is counted; transformed repeats test coordinate invariance.\n"
             f"Native collision cylinders: radius {radius_m * 1000:g} mm, half-height {half_height_m * 1000:g} mm. Local axes are not anatomical front/outer/top labels.\n"
             "Not cap CAD. Visible upper-endcap dots are projected for display; lower-endcap points are hidden. Forces and navigation usefulness are not evaluated.",
             ha="center", va="center", fontsize=10, linespacing=1.6)
    fig.subplots_adjust(top=0.885, bottom=0.14, left=0.075, right=0.82, wspace=0.35, hspace=0.39)
    fig.savefig(output_path, dpi=170, facecolor="white")
    plt.close(fig)
    return {"image": str(output_path), "source": str(Path(raw_path)),
            "status": "fixture_qa" if any(grouped.values()) else "no_data",
            "provenance": "controlled_geometry_fixture_not_navigation_trials",
            "sides": {side: {key: value for key, value in values.items()
                             if key in ("unique_probe_positions", "endcap_probe_positions")}
                      for side, values in measurements.items()},
            "radius_m": radius_m, "half_height_m": half_height_m,
            "task_contact_rates_valid": False, "navigation_recommendations_valid": False}
