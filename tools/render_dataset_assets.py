"""Render VoxFeat-5 website figures through NerVE-LoSF's PyVista/VTK renderer."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
KIND_FILES = {
    "smooth": "smooth_00000_d01.npz",
    # 选择比例适中的样本，并从折痕两侧同时可见的方向观察；原样本过于狭长，
    # 折痕在投影中与外轮廓重合，缩小到网页宽度后很难辨认。
    "crease": "crease_00003_d01.npz",
    "cusps": "cusps_00000_d01.npz",
    "saddle": "saddle_00070_d01.npz",
    "corner": "corner_00094_d01.npz",
    "cylinder": "cylinder_00000_d01.npz",
    "cone": "cone_00000_d01.npz",
    "cuboid": "cuboid_00081_d01.npz",
    "internal": "internal_00270_d01.npz",  # curved_sheets
    "line": "line_00001_d01.npz",          # round_capped_cylinder_medial
}
INTERNAL_SAMPLES = (
    ("box-medial", "internal_00000_d01.npz"),
    ("convex-tetrahedron", "internal_00150_d01.npz"),
    ("convex-wedge", "internal_00151_d01.npz"),
    ("convex-polygonal-prism", "internal_00152_d01.npz"),
    ("convex-frustum", "internal_00153_d01.npz"),
    ("convex-perturbed-octahedron", "internal_00154_d01.npz"),
    ("convex-random-hull", "internal_00155_d01.npz"),
    ("curved-sheets", "internal_00270_d01.npz"),
)
LINE_SAMPLES = (
    ("torus-medial", "line_00000_d01.npz"),
    ("round-capped-cylinder-medial", "line_00001_d01.npz"),
    ("arc-tube-medial", "line_00002_d01.npz"),
    ("parabolic-tube-medial", "line_00003_d01.npz"),
    ("helix-tube-medial", "line_00004_d01.npz"),
    ("flat-capped-cylinder-medial", "line_00005_d01.npz"),
    ("flat-arc-tube-medial", "line_00006_d01.npz"),
    ("variable-arc-tube-medial", "line_00007_d01.npz"),
    ("variable-parabolic-tube-medial", "line_00008_d01.npz"),
    ("variable-helix-tube-medial", "line_00009_d01.npz"),
    ("variable-flat-arc-tube-medial", "line_00010_d01.npz"),
    ("variable-flat-parabolic-tube-medial", "line_00011_d01.npz"),
    ("variable-flat-helix-tube-medial", "line_00012_d01.npz"),
)
VIEWS = {
    "smooth": (-58, 27), "crease": (-105, -30), "cusps": (-48, 22),
    "saddle": (60, 35), "corner": (-48, 28), "cylinder": (-52, 22),
    "cone": (-48, 22), "cuboid": (-42, 25), "internal": (-50, 22),
    "line": (-50, 24),
}
VIEW_OVERRIDES = {
    # Planar medial families face their largest-area sheet toward the camera.
    # This separates front and rear junctions and avoids the misleading wireframe look.
    "internal_00000_d01.npz": (45, 0),
    "internal_00150_d01.npz": (146, 28),
    "internal_00151_d01.npz": (6, 19),
    "internal_00152_d01.npz": (34, 31),
    "internal_00153_d01.npz": (139, 53),
    "internal_00154_d01.npz": (-152, 28),
    "internal_00155_d01.npz": (-42, 27),
    "internal_00270_d01.npz": (-58, 18),
    "line_00000_d01.npz": (-42, 32),
    "line_00004_d01.npz": (-42, 18),
    "line_00009_d01.npz": (-42, 18),
    "line_00012_d01.npz": (-42, 18),
}


def load_project(project_root):
    sys.path.insert(0, str(project_root))
    from utils.geometry_render import (draw_labeled_geometry_vector,
                                       render_labeled_geometry,
                                       render_labeled_geometry_vector)
    from utils.geometry import evaluate_curve
    from utils.prepare_data.export_geometry import line_source_mesh, scene_mesh
    return (render_labeled_geometry, render_labeled_geometry_vector,
            draw_labeled_geometry_vector, evaluate_curve,
            line_source_mesh, scene_mesh)


def sample_geometry(dataset_root, filename, kind, scene_mesh, evaluate_curve):
    path = dataset_root / "train" / filename
    with np.load(path, allow_pickle=False) as data:
        params = json.loads(str(data["parameters_json"]))
        vertices, faces, labels = scene_mesh(
            kind, params, resolution=64, feature_data=data,
            return_feature_vertices=True)
        coefficients = np.asarray(data["curve_coefficients"])
        domains = np.asarray(data["curve_domains"], dtype=np.float64).reshape(-1, 2)
        curve_kinds = (np.asarray(data["curve_kinds"], dtype=np.int64)
                       if "curve_kinds" in data else np.zeros(len(coefficients), dtype=np.int64))
        curve_types = np.asarray(data["curve_types"], dtype=np.int64)
        feature_curves = {label: [] for label in range(1, 5)}
        for coefficient, domain, curve_kind, label in zip(
                coefficients, domains, curve_kinds, curve_types):
            turns = abs(float(domain[1]-domain[0]))/(2*np.pi)
            count = max(129, int(np.ceil(turns*192))+1)
            parameter = np.linspace(domain[0], domain[1], count)
            feature_curves[int(label)].append(
                evaluate_curve(coefficient, parameter, int(curve_kind)))
        special_points = np.asarray(data.get("sharp_vertices", []), dtype=np.float64).reshape(-1, 3)
        special_labels = np.asarray(data.get("sharp_vertex_types", []), dtype=np.int64).reshape(-1)
    return (path, params, vertices, faces, labels, feature_curves,
            special_points, special_labels)


def render_sample(dataset_root, filename, kind, scene_mesh, line_source_mesh,
                  render_labeled_geometry, render_labeled_geometry_vector,
                  evaluate_curve, *, size=(900, 700),
                  include_source=True, vector_base=None):
    (path, params, vertices, faces, labels, feature_curves,
     special_points, special_labels) = sample_geometry(
        dataset_root, filename, kind, scene_mesh, evaluate_curve)
    source_vertices = source_faces = None
    if kind == "line" and include_source:
        source_vertices, source_faces = line_source_mesh(params, resolution=64)
    azimuth, elevation = VIEW_OVERRIDES.get(filename, VIEWS[kind])
    image = render_labeled_geometry(
        vertices, faces, labels, source_vertices=source_vertices,
        source_faces=source_faces, closed_line=bool(params.get("closed", False)),
        window_size=size, azimuth=azimuth, elevation=elevation,
        background="#FFFFFF",
        feature_curves=feature_curves,
        special_points=special_points, special_labels=special_labels)
    if vector_base is not None:
        render_labeled_geometry_vector(
            vertices, faces, labels,
            [vector_base.with_suffix(".svg"), vector_base.with_suffix(".pdf")],
            figsize=(size[0]/100, size[1]/100),
            background="#FFFFFF",
            source_vertices=source_vertices, source_faces=source_faces,
            closed_line=bool(params.get("closed", False)),
            azimuth=azimuth, elevation=elevation,
            feature_curves=feature_curves, special_points=special_points,
            special_labels=special_labels,
            hide_occluded_features=kind in ("crease", "saddle", "internal"))
    return path, Image.fromarray(image)


def save_kind_images(dataset_root, output, render_labeled_geometry,
                     render_labeled_geometry_vector, evaluate_curve,
                     line_source_mesh, scene_mesh):
    for kind, filename in KIND_FILES.items():
        _, image = render_sample(
            dataset_root, filename, kind, scene_mesh, line_source_mesh,
            render_labeled_geometry, render_labeled_geometry_vector,
            evaluate_curve, size=(900, 700),
            vector_base=output/f"kind-{kind}")
        image.save(output / f"kind-{kind}.png", optimize=True)
    for prefix, kind, samples in (("internal", "internal", INTERNAL_SAMPLES),
                                  ("line", "line", LINE_SAMPLES)):
        for slug, filename in samples:
            _, image = render_sample(
                dataset_root, filename, kind, scene_mesh, line_source_mesh,
                render_labeled_geometry, render_labeled_geometry_vector,
                evaluate_curve, size=(760, 570),
                include_source=(kind == "line"),
                vector_base=output/f"{prefix}-{slug}")
            image.save(output / f"{prefix}-{slug}.png", optimize=True)


def save_class_overview(dataset_root, output, draw_labeled_geometry_vector,
                        evaluate_curve, scene_mesh):
    """把三个互补场景合成连续大图，覆盖五类且不重复绘制smooth/boundary。"""
    import matplotlib.pyplot as plt

    scenes = (
        ("crease", KIND_FILES["crease"], "surface / external / boundary"),
        ("internal", "internal_00270_d01.npz", "internal seam + boundary"),
        ("line", "line_00005_d01.npz", "line + boundary sheets"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(16, 5.2), facecolor="#FFFFFF")
    for axis, (kind, filename, title) in zip(axes, scenes):
        axis.set_facecolor("#FFFFFF")
        (_, params, vertices, faces, labels, curves,
         special_points, special_labels) = sample_geometry(
            dataset_root, filename, kind, scene_mesh, evaluate_curve)
        azimuth, elevation = VIEW_OVERRIDES.get(filename, VIEWS[kind])
        draw_labeled_geometry_vector(
            axis, vertices, faces, labels,
            closed_line=bool(params.get("closed", False)),
            feature_curves=curves, special_points=special_points,
            special_labels=special_labels, azimuth=azimuth, elevation=elevation,
            hide_occluded_features=kind in ("crease", "saddle", "internal"))
        axis.set_title(title, fontsize=12, fontweight="semibold", color="#363636", pad=8)
    figure.subplots_adjust(left=.01, right=.99, top=.91, bottom=.01, wspace=.02)
    for suffix in (".svg", ".pdf", ".png"):
        figure.savefig(output/f"class-overview{suffix}", dpi=180,
                       facecolor="#FFFFFF", bbox_inches="tight", pad_inches=.03)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (renderer, vector_renderer, draw_vector, evaluate_curve,
     line_source_mesh, scene_mesh) = load_project(args.project_root)
    save_kind_images(args.dataset_root, args.output, renderer, vector_renderer,
                     evaluate_curve, line_source_mesh, scene_mesh)
    save_class_overview(args.dataset_root, args.output, draw_vector,
                        evaluate_curve, scene_mesh)


if __name__ == "__main__":
    main()
