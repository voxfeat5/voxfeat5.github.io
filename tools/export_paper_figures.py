"""Export publication-ready figures using the approved VTK camera states.

Dense translucent triangle meshes produce hairline seams in pure SVG/PDF
renderers. This exporter re-renders the original PyVista scene at high
resolution and packages that exact view as a 600-DPI PDF. It prioritizes
faithful camera, smooth transparency, and reliable print appearance.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


SITE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAMERA_DIR = SITE_ROOT / "output" / "figure_exports"
DEFAULT_OUTPUT_DIR = SITE_ROOT / "output" / "paper_figures"
OVERVIEW_KEYS = (
    "overview_surface_external_boundary",
    "overview_external_cuboid",
    "overview_internal_seam_boundary",
    "overview_line_boundary_sheets",
)


def _load_project(project_root: Path):
    project_root = project_root.resolve()
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    import pyvista as pv
    from utils.geometry import evaluate_curve
    from utils.geometry_render import add_labeled_geometry
    from utils.prepare_data.export_geometry import line_source_mesh, scene_mesh
    return pv, evaluate_curve, add_labeled_geometry, line_source_mesh, scene_mesh


def _read_records(camera_dir: Path):
    records = []
    for path in sorted(camera_dir.glob("*.camera.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["camera_json"] = path
        records.append(payload)
    if not records:
        raise FileNotFoundError(f"No camera JSON files found in {camera_dir}")
    return records


def _load_scene(record, evaluate_curve, line_source_mesh, scene_mesh):
    figure = record["figure"]
    scene_path = Path(record["scene_path"])
    if not scene_path.is_file():
        scene_path = Path(record["dataset_root"]) / "train" / figure["filename"]
    if not scene_path.is_file():
        raise FileNotFoundError(f"Scene not found: {scene_path}")

    with np.load(scene_path, allow_pickle=False) as data:
        params = json.loads(str(data["parameters_json"]))
        vertices, faces, labels = scene_mesh(
            figure["kind"], params, resolution=64, feature_data=data,
            return_feature_vertices=True)
        coefficients = np.asarray(data["curve_coefficients"])
        domains = np.asarray(data["curve_domains"], dtype=np.float64).reshape(-1, 2)
        curve_kinds = (np.asarray(data["curve_kinds"], dtype=np.int64)
                       if "curve_kinds" in data else
                       np.zeros(len(coefficients), dtype=np.int64))
        curve_types = np.asarray(data["curve_types"], dtype=np.int64)
        curves = {label: [] for label in range(1, 5)}
        for coefficient, domain, curve_kind, label in zip(
                coefficients, domains, curve_kinds, curve_types):
            turns = abs(float(domain[1] - domain[0])) / (2 * np.pi)
            count = max(129, int(np.ceil(turns * 192)) + 1)
            parameter = np.linspace(domain[0], domain[1], count)
            curves[int(label)].append(
                evaluate_curve(coefficient, parameter, int(curve_kind)))
        special_points = np.asarray(
            data.get("sharp_vertices", []), dtype=np.float64).reshape(-1, 3)
        special_labels = np.asarray(
            data.get("sharp_vertex_types", []), dtype=np.int64).reshape(-1)

    source_vertices = source_faces = None
    if figure["kind"] == "line" and bool(figure.get("include_source", False)):
        source_vertices, source_faces = line_source_mesh(params, resolution=64)
    return {
        "params": params,
        "vertices": vertices,
        "faces": faces,
        "labels": labels,
        "curves": curves,
        "special_points": special_points,
        "special_labels": special_labels,
        "source_vertices": source_vertices,
        "source_faces": source_faces,
    }


def _apply_camera(plotter, camera):
    """Restore every saved VTK camera property, including roll and perspective."""
    plotter.camera.position = camera["position"]
    plotter.camera.focal_point = camera["focal_point"]
    plotter.camera.up = camera["view_up"]
    plotter.camera.view_angle = float(camera["view_angle"])
    plotter.camera.SetParallelProjection(bool(camera["parallel_projection"]))
    plotter.camera.parallel_scale = float(camera["parallel_scale"])
    plotter.camera.clipping_range = camera["clipping_range"]


def _render_exact(record, scene, pv, add_labeled_geometry, scale):
    width, height = map(int, record.get("window_size", (900, 700)))
    render_size = (width * scale, height * scale)
    rendering = record.get("rendering", {})
    plotter = pv.Plotter(off_screen=True, window_size=render_size)
    plotter.set_background("#FFFFFF")
    try:
        plotter.enable_anti_aliasing("ssaa")
    except (ValueError, RuntimeError):
        pass
    add_labeled_geometry(
        plotter, scene["vertices"], scene["faces"], scene["labels"],
        source_vertices=scene["source_vertices"],
        source_faces=scene["source_faces"],
        closed_line=bool(scene["params"].get("closed", False)),
        feature_curves=scene["curves"],
        special_points=scene["special_points"],
        special_labels=scene["special_labels"],
        source_color="#CBD5E1", source_opacity=.24,
        source_edge_color="#64748B", source_line_width=1. * scale,
        surface_color=rendering.get("surface_color", "#A7B8C2"),
        surface_opacity=float(rendering.get("surface_opacity", .42)),
        surface_show_edges=True,
        surface_edge_color=rendering.get("mesh_edge_color", "#9A7B18"),
        surface_line_width=1. * scale,
        feature_line_width=5. * scale,
        special_point_size=19. * scale)
    mesh_edges_visible = bool(rendering.get("mesh_edges_visible", False))
    for actor in plotter.renderer.actors.values():
        try:
            prop = actor.GetProperty()
            if not prop.GetEdgeVisibility():
                continue
            # Dense smooth-shaded meshes expose their triangulation through
            # tiny normal variations at print resolution. The approved PNGs
            # use an almost uniform translucent surface, so the paper export
            # disables lighting on surface actors and keeps analytic feature
            # curves as the only deliberate line structure.
            prop.LightingOff()
            if not mesh_edges_visible:
                prop.SetEdgeVisibility(False)
        except AttributeError:
            continue
    _apply_camera(plotter, record["camera"])
    plotter.render()
    image = plotter.screenshot(
        return_img=True, transparent_background=False, window_size=render_size)
    plotter.close()
    return Image.fromarray(np.asarray(image)[..., :3].astype(np.uint8), "RGB")


def _paper_stem(key: str) -> str:
    return key.replace("_", "-")


def _save_exact_outputs(image, stem, output_dir, dpi):
    png_path = output_dir / "png" / f"{stem}.png"
    pdf_path = output_dir / "pdf" / f"{stem}.pdf"
    png_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(png_path, optimize=True)
    image.save(pdf_path, "PDF", resolution=float(dpi), quality=100, subsampling=0)
    return png_path, pdf_path


def _crop_white(image, pad_fraction=.025):
    array = np.asarray(image.convert("RGB"))
    mask = np.any(array < 248, axis=2)
    if not np.any(mask):
        return image.copy()
    rows, columns = np.nonzero(mask)
    x0, x1 = int(columns.min()), int(columns.max()) + 1
    y0, y1 = int(rows.min()), int(rows.max()) + 1
    pad = max(8, int(round(max(x1 - x0, y1 - y0) * pad_fraction)))
    return image.crop((max(0, x0 - pad), max(0, y0 - pad),
                       min(image.width, x1 + pad), min(image.height, y1 + pad)))


def _make_overview(images_by_key):
    panels = [_crop_white(images_by_key[key]) for key in OVERVIEW_KEYS]
    target_height = min(panel.height for panel in panels)
    resized = []
    for panel in panels:
        width = max(1, int(round(panel.width * target_height / panel.height)))
        resized.append(panel.resize((width, target_height), Image.Resampling.LANCZOS))
    gap = max(24, target_height // 18)
    canvas = Image.new(
        "RGB", (sum(panel.width for panel in resized) + gap * 3, target_height),
        "white")
    x = 0
    for panel in resized:
        canvas.paste(panel, (x, 0))
        x += panel.width + gap
    return canvas


def _write_manifest(records, output_dir, scale, dpi):
    lines = [
        "# VoxFeat-5 paper figures",
        "",
        "These PDFs are exact-camera, high-resolution renders of the approved PyVista views.",
        f"Each scene is rendered at {scale}x its saved PNG dimensions and packaged at {dpi} DPI.",
        "The translucent surfaces are intentionally rasterized to prevent triangle seams and moire patterns.",
        "The files prioritize visual fidelity and reliable printing over pure-vector mesh surfaces.",
        "",
        "## LaTeX",
        "",
        "```latex",
        r"\includegraphics[width=\linewidth]{path/to/figure.pdf}",
        "```",
        "",
        "## Figures",
        "",
    ]
    for record in records:
        stem = _paper_stem(record["figure"]["key"])
        lines.append(f"- `{stem}.pdf` - {record['figure']['title']}")
    lines.extend(["- `overview-four-panel.pdf` - four-panel introduction overview", ""])
    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Export exact-camera, seam-free publication PDFs")
    parser.add_argument("--camera-dir", type=Path, default=DEFAULT_CAMERA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--scale", type=int, default=4,
                        help="Render scale relative to the saved PNG size")
    parser.add_argument("--dpi", type=int, default=600,
                        help="DPI metadata used when packaging the PDF")
    parser.add_argument("--only", action="append", default=[],
                        help="Export only this figure key; may be repeated")
    args = parser.parse_args()
    if args.scale < 1 or args.dpi < 72:
        raise ValueError("scale must be >= 1 and dpi must be >= 72")

    camera_dir = args.camera_dir.resolve()
    output_dir = args.output_dir.resolve()
    records = _read_records(camera_dir)
    if args.only:
        requested = set(args.only)
        available = {record["figure"]["key"] for record in records}
        unknown = sorted(requested - available)
        if unknown:
            raise KeyError(f"Unknown figure keys: {unknown}")
        records = [record for record in records
                   if record["figure"]["key"] in requested]
    project_roots = {Path(record["nerve_root"]).resolve() for record in records}
    if len(project_roots) != 1:
        raise ValueError(f"Camera records reference multiple projects: {project_roots}")
    (pv, evaluate_curve, add_labeled_geometry,
     line_source_mesh, scene_mesh) = _load_project(project_roots.pop())

    output_dir.mkdir(parents=True, exist_ok=True)
    images_by_key = {}
    for index, record in enumerate(records, 1):
        key = record["figure"]["key"]
        scene = _load_scene(
            record, evaluate_curve, line_source_mesh, scene_mesh)
        image = _render_exact(record, scene, pv, add_labeled_geometry, args.scale)
        images_by_key[key] = image
        _, pdf_path = _save_exact_outputs(
            image, _paper_stem(key), output_dir, args.dpi)
        print(f"[{index:02d}/{len(records):02d}] {key} -> {pdf_path.name}")

    overview_exported = all(key in images_by_key for key in OVERVIEW_KEYS)
    if overview_exported:
        overview = _make_overview(images_by_key)
        _save_exact_outputs(overview, "overview-four-panel", output_dir, args.dpi)
    _write_manifest(records, output_dir, args.scale, args.dpi)
    print(f"Exported {len(records) + int(overview_exported)} exact-view PNG/PDF pairs to {output_dir}")


if __name__ == "__main__":
    main()
