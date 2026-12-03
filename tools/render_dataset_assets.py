"""Render publication-ready VoxFeat-5 figures from real NPZ samples.

The script imports the dataset's analytic exporter instead of reconstructing a
mesh from the sampled point cloud. This keeps screenshots consistent with the
released OBJ geometry and its fixed five-class vertex palette.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


CLASS_NAMES = ("non_feature", "external", "internal", "line", "boundary")
CLASS_LABELS = ("Smooth region", "Exterior crease", "Internal seam", "Medial line", "Open boundary")
KIND_FILES = {
    "smooth": "smooth_00000_d01.npz",
    "crease": "crease_00000_d01.npz",
    "cusps": "cusps_00000_d01.npz",
    "saddle": "saddle_00000_d01.npz",
    "corner": "corner_00000_d01.npz",
    "cylinder": "cylinder_00000_d01.npz",
    "cone": "cone_00000_d01.npz",
    "cuboid": "cuboid_00000_d01.npz",
    "internal": "internal_00270_d01.npz",  # curved_sheets
    "line": "line_00000_d01.npz",          # torus_medial
}
CLASS_SAMPLES = {
    "non_feature": ("smooth", KIND_FILES["smooth"]),
    "external": ("crease", KIND_FILES["crease"]),
    "internal": ("internal", KIND_FILES["internal"]),
    "line": ("line", KIND_FILES["line"]),
    "boundary": ("smooth", KIND_FILES["smooth"]),
}
VIEWS = {
    "smooth": (24, -58), "crease": (28, -57), "cusps": (26, -52),
    "saddle": (28, -52), "corner": (27, -51), "cylinder": (25, -55),
    "cone": (23, -52), "cuboid": (23, -48), "internal": (18, -58),
    "line": (28, -48),
}


def load_exporter(project_root: Path):
    sys.path.insert(0, str(project_root))
    from utils.prepare_data.export_geometry import (  # pylint: disable=import-outside-toplevel
        CLASS_COLOR_RGB, line_source_mesh, scene_mesh)
    return CLASS_COLOR_RGB, line_source_mesh, scene_mesh


def sample_geometry(dataset_root, filename, kind, scene_mesh):
    path = dataset_root / "train" / filename
    with np.load(path, allow_pickle=False) as data:
        params = json.loads(str(data["parameters_json"]))
        vertices, faces, labels = scene_mesh(
            kind, params, resolution=64, feature_data=data,
            return_feature_vertices=True)
    return path, params, vertices, faces, labels


def equalize_axes(ax, arrays, margin=0.08):
    points = np.concatenate([np.asarray(array).reshape(-1, 3) for array in arrays if len(array)])
    lo, hi = points.min(axis=0), points.max(axis=0)
    center = (lo + hi) / 2
    radius = max((hi - lo).max() / 2, 1e-4) * (1 + margin)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1))


def render_geometry(ax, kind, params, vertices, faces, labels, palette,
                    line_source_mesh, target_class=None):
    colors = palette[np.asarray(labels, dtype=np.int64)]
    if target_class is not None:
        target = CLASS_NAMES.index(target_class)
        non_target = (labels != 0) & (labels != target)
        colors = colors.copy()
        colors[non_target] = 0.78 * colors[non_target] + 0.22

    extents = [vertices]
    if kind == "line":
        source_vertices, source_faces = line_source_mesh(params, resolution=64)
        if len(source_faces):
            source = Poly3DCollection(
                source_vertices[source_faces], facecolors="#dce6eb",
                edgecolors="#9db2bf", linewidths=0.12, alpha=0.34)
            ax.add_collection3d(source)
            extents.append(source_vertices)

    if len(faces):
        face_colors = colors[faces].mean(axis=1)
        surface = Poly3DCollection(
            vertices[faces], facecolors=face_colors, edgecolors="#274b63",
            linewidths=0.10, alpha=0.97)
        ax.add_collection3d(surface)
    else:
        ax.plot(vertices[:, 0], vertices[:, 1], vertices[:, 2],
                color=palette[3], linewidth=4.0, solid_capstyle="round")

    for label in range(1, 5):
        selected = labels == label
        if np.any(selected):
            if target_class is not None and label != CLASS_NAMES.index(target_class):
                continue
            size = 5 if label == 4 else 13
            ax.scatter(*vertices[selected].T, s=size, c=[colors[selected][0]],
                       depthshade=False, edgecolors="white", linewidths=0.22)
            if kind == "internal" and label == 2:
                ax.plot(*vertices[selected].T, color=palette[label], linewidth=3.2)

    equalize_axes(ax, extents)
    elev, azim = VIEWS[kind]
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_proj_type("persp", focal_length=0.9)


def save_kind_images(dataset_root, output, palette, line_source_mesh, scene_mesh):
    for kind, filename in KIND_FILES.items():
        _, params, vertices, faces, labels = sample_geometry(
            dataset_root, filename, kind, scene_mesh)
        fig = plt.figure(figsize=(6.4, 5.0), facecolor="#f5f7f7")
        ax = fig.add_subplot(111, projection="3d", facecolor="#f5f7f7")
        render_geometry(ax, kind, params, vertices, faces, labels,
                        palette, line_source_mesh)
        fig.savefig(output / f"kind-{kind}.png", dpi=180, bbox_inches="tight",
                    pad_inches=0.03, facecolor=fig.get_facecolor())
        plt.close(fig)


def save_class_overview(dataset_root, output, palette, line_source_mesh, scene_mesh):
    fig = plt.figure(figsize=(16, 4.8), facecolor="#eef3f5")
    axes = [fig.add_subplot(1, 5, index, projection="3d", facecolor="#f8fafb")
            for index in range(1, 6)]

    for class_id, (target, (kind, filename)) in enumerate(CLASS_SAMPLES.items()):
        ax = axes[class_id]
        path, params, vertices, faces, labels = sample_geometry(
            dataset_root, filename, kind, scene_mesh)
        render_geometry(ax, kind, params, vertices, faces, labels,
                        palette, line_source_mesh, target_class=target)
        ax.text2D(0.05, 0.92, f"{class_id:02d}  {CLASS_LABELS[class_id]}",
                  transform=ax.transAxes, color="#102840", fontsize=13,
                  fontweight="bold")
        ax.text2D(0.05, 0.84, class_id and CLASS_NAMES[class_id] or "non_feature",
                  transform=ax.transAxes, color=palette[class_id], fontsize=10,
                  family="monospace", fontweight="bold")
        ax.text2D(0.05, 0.05, path.name, transform=ax.transAxes,
                  color="#718594", fontsize=7, family="monospace")

    legend = [Patch(facecolor=palette[i], edgecolor="none", label=CLASS_NAMES[i])
              for i in range(5)]
    fig.legend(handles=legend, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.012), fontsize=10)
    fig.suptitle("Five geometric roles, one consistent label space",
                 x=0.055, y=0.985, ha="left", color="#102840",
                 fontsize=22, fontweight="bold")
    fig.subplots_adjust(left=0.025, right=0.985, top=0.86, bottom=0.16,
                        wspace=0.06)
    fig.savefig(output / "class-overview.png", dpi=180,
                facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    palette, line_source_mesh, scene_mesh = load_exporter(args.project_root)
    save_kind_images(args.dataset_root, args.output, palette, line_source_mesh, scene_mesh)
    save_class_overview(args.dataset_root, args.output, palette, line_source_mesh, scene_mesh)


if __name__ == "__main__":
    main()
