"""VoxFeat-5 数据集主页插图的交互式相机与截图导出工具。

界面沿用 ``view_medial_qt.py`` 的 PyVistaQt 交互方式，但每个启动脚本只加载
一张指定插图。用户可以旋转、缩放、调整输出尺寸，然后导出 PNG 和同名 JSON
相机参数；JSON 用于后续复现 SVG/PDF 矢量图。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from pyvistaqt import QtInteractor


SITE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NERVE_ROOT = Path(os.environ.get(
    "NERVE_LOSF_ROOT", "E:/coding/python/SurfaceReconstruction/NerVE-LoSF"))
_bootstrap = argparse.ArgumentParser(add_help=False)
_bootstrap.add_argument("--nerve-root", type=Path, default=DEFAULT_NERVE_ROOT)
_bootstrap_args, _ = _bootstrap.parse_known_args()
NERVE_ROOT = _bootstrap_args.nerve_root.resolve()
if str(NERVE_ROOT) not in sys.path:
    sys.path.insert(0, str(NERVE_ROOT))

from utils.geometry import evaluate_curve  # noqa: E402
from utils.geometry_render import add_labeled_geometry, set_geometry_camera  # noqa: E402
from utils.labels import CLASS_COLOR_HEX  # noqa: E402
from utils.prepare_data.export_geometry import line_source_mesh, scene_mesh  # noqa: E402


DEFAULT_DATASET_ROOT = Path(os.environ.get(
    "VOXFEAT5_DATASET_ROOT", "H:/NerVE-LoSF-datasets/voxfeat5_v1_k128"))
DEFAULT_OUTPUT_ROOT = SITE_ROOT / "output" / "figure_exports"


@dataclass(frozen=True)
class FigureSpec:
    key: str
    title: str
    kind: str
    filename: str
    azimuth: float
    elevation: float
    width: int = 900
    height: int = 700
    include_source: bool = False
    note: str = ""


def _spec(key, title, kind, filename, view, *, size=(900, 700),
          include_source=False, note=""):
    return FigureSpec(key, title, kind, filename, view[0], view[1],
                      size[0], size[1], include_source, note)


FIGURE_SPECS = {
    "overview_surface_external_boundary": _spec(
        "overview_surface_external_boundary", "Overview · surface / external / boundary",
        "crease", "crease_00003_d01.npz", (-105, -30),
        note="首图左侧子图；导出后与另外两个 overview 子图合成。"),
    "overview_external_cuboid": _spec(
        "overview_external_cuboid", "Overview · external cuboid",
        "cuboid", "cuboid_00080_d01.npz", (-42, 25),
        note="首图第二个子图；中等纵横比，用于清晰展示 external 边。"),
    "overview_internal_seam_boundary": _spec(
        "overview_internal_seam_boundary", "Overview · internal seam + boundary",
        "internal", "internal_00270_d01.npz", (-58, 18),
        note="首图中间子图；导出后与另外两个 overview 子图合成。"),
    "overview_line_boundary_sheets": _spec(
        "overview_line_boundary_sheets", "Overview · line + boundary sheets",
        "line", "line_00005_d01.npz", (-50, 24), include_source=False,
        note="首图右侧子图；故意不显示生成圆柱，只显示混合维中轴目标。"),

    "kind_smooth": _spec("kind_smooth", "Kind · smooth", "smooth", "smooth_00000_d01.npz", (-58, 27)),
    "kind_crease": _spec("kind_crease", "Kind · crease", "crease", "crease_00003_d01.npz", (-105, -30)),
    "kind_cusps": _spec("kind_cusps", "Kind · cusps", "cusps", "cusps_00000_d01.npz", (-48, 22)),
    "kind_saddle": _spec("kind_saddle", "Kind · saddle", "saddle", "saddle_00070_d01.npz", (60, 35)),
    "kind_corner": _spec("kind_corner", "Kind · corner", "corner", "corner_00094_d01.npz", (-48, 28)),
    "kind_cylinder": _spec("kind_cylinder", "Kind · cylinder", "cylinder", "cylinder_00000_d01.npz", (-52, 22)),
    "kind_cone": _spec("kind_cone", "Kind · cone", "cone", "cone_00000_d01.npz", (-48, 22)),
    "kind_cuboid": _spec("kind_cuboid", "Kind · cuboid", "cuboid", "cuboid_00081_d01.npz", (-42, 25)),
    "internal_box_medial": _spec("internal_box_medial", "Internal · box_medial", "internal", "internal_00000_d01.npz", (45, 0), size=(760, 570)),
    "internal_convex_tetrahedron": _spec("internal_convex_tetrahedron", "Internal · convex_medial / tetrahedron", "internal", "internal_00150_d01.npz", (146, 28), size=(760, 570)),
    "internal_convex_wedge": _spec("internal_convex_wedge", "Internal · convex_medial / wedge", "internal", "internal_00151_d01.npz", (6, 19), size=(760, 570)),
    "internal_convex_polygonal_prism": _spec("internal_convex_polygonal_prism", "Internal · convex_medial / polygonal_prism", "internal", "internal_00152_d01.npz", (34, 31), size=(760, 570)),
    "internal_convex_frustum": _spec("internal_convex_frustum", "Internal · convex_medial / frustum", "internal", "internal_00153_d01.npz", (139, 53), size=(760, 570)),
    "internal_convex_perturbed_octahedron": _spec("internal_convex_perturbed_octahedron", "Internal · convex_medial / perturbed_octahedron", "internal", "internal_00154_d01.npz", (-152, 28), size=(760, 570)),
    "internal_convex_random_hull": _spec("internal_convex_random_hull", "Internal · convex_medial / random_hull", "internal", "internal_00155_d01.npz", (-42, 27), size=(760, 570)),
    "internal_curved_sheets": _spec("internal_curved_sheets", "Internal · curved_sheets", "internal", "internal_00270_d01.npz", (-58, 18), size=(760, 570)),

    "line_torus_medial": _spec("line_torus_medial", "Line · torus_medial", "line", "line_00000_d01.npz", (-42, 32), size=(760, 570), include_source=True),
    "line_round_capped_cylinder_medial": _spec("line_round_capped_cylinder_medial", "Line · round_capped_cylinder_medial", "line", "line_00001_d01.npz", (-50, 24), size=(760, 570), include_source=True),
    "line_arc_tube_medial": _spec("line_arc_tube_medial", "Line · arc_tube_medial", "line", "line_00002_d01.npz", (-50, 24), size=(760, 570), include_source=True),
    "line_parabolic_tube_medial": _spec("line_parabolic_tube_medial", "Line · parabolic_tube_medial", "line", "line_00003_d01.npz", (-50, 24), size=(760, 570), include_source=True),
    "line_helix_tube_medial": _spec("line_helix_tube_medial", "Line · helix_tube_medial", "line", "line_00004_d01.npz", (-42, 18), size=(760, 570), include_source=True),
    "line_flat_capped_cylinder_medial": _spec("line_flat_capped_cylinder_medial", "Line · flat_capped_cylinder_medial", "line", "line_00005_d01.npz", (-50, 24), size=(760, 570), include_source=True),
    "line_flat_arc_tube_medial": _spec("line_flat_arc_tube_medial", "Line · flat_arc_tube_medial", "line", "line_00006_d01.npz", (-50, 24), size=(760, 570), include_source=True),
    "line_variable_arc_tube_medial": _spec("line_variable_arc_tube_medial", "Line · variable_arc_tube_medial", "line", "line_00007_d01.npz", (-50, 24), size=(760, 570), include_source=True),
    "line_variable_parabolic_tube_medial": _spec("line_variable_parabolic_tube_medial", "Line · variable_parabolic_tube_medial", "line", "line_00008_d01.npz", (-50, 24), size=(760, 570), include_source=True),
    "line_variable_helix_tube_medial": _spec("line_variable_helix_tube_medial", "Line · variable_helix_tube_medial", "line", "line_00009_d01.npz", (-42, 18), size=(760, 570), include_source=True),
    "line_variable_flat_arc_tube_medial": _spec("line_variable_flat_arc_tube_medial", "Line · variable_flat_arc_tube_medial", "line", "line_00010_d01.npz", (-50, 24), size=(760, 570), include_source=True),
    "line_variable_flat_parabolic_tube_medial": _spec("line_variable_flat_parabolic_tube_medial", "Line · variable_flat_parabolic_tube_medial", "line", "line_00011_d01.npz", (-50, 24), size=(760, 570), include_source=True),
    "line_variable_flat_helix_tube_medial": _spec("line_variable_flat_helix_tube_medial", "Line · variable_flat_helix_tube_medial", "line", "line_00012_d01.npz", (-42, 18), size=(760, 570), include_source=True),
}


FIGURE_TREE = (
    ("Introduction · overview", (
        "overview_surface_external_boundary",
        "overview_external_cuboid",
        "overview_internal_seam_boundary",
        "overview_line_boundary_sheets",
    )),
    ("smooth", ("kind_smooth",)),
    ("crease", ("kind_crease",)),
    ("cusps", ("kind_cusps",)),
    ("saddle", ("kind_saddle",)),
    ("corner", ("kind_corner",)),
    ("cylinder", ("kind_cylinder",)),
    ("cone", ("kind_cone",)),
    ("cuboid", ("kind_cuboid",)),
    ("internal", (
        "internal_box_medial",
        "internal_convex_tetrahedron",
        "internal_convex_wedge",
        "internal_convex_polygonal_prism",
        "internal_convex_frustum",
        "internal_convex_perturbed_octahedron",
        "internal_convex_random_hull",
        "internal_curved_sheets",
    )),
    ("line", (
        "line_torus_medial",
        "line_round_capped_cylinder_medial",
        "line_arc_tube_medial",
        "line_parabolic_tube_medial",
        "line_helix_tube_medial",
        "line_flat_capped_cylinder_medial",
        "line_flat_arc_tube_medial",
        "line_variable_arc_tube_medial",
        "line_variable_parabolic_tube_medial",
        "line_variable_helix_tube_medial",
        "line_variable_flat_arc_tube_medial",
        "line_variable_flat_parabolic_tube_medial",
        "line_variable_flat_helix_tube_medial",
    )),
)


def _load_geometry(dataset_root, spec):
    path = dataset_root / "train" / spec.filename
    if not path.is_file():
        raise FileNotFoundError(f"找不到场景：{path}")
    with np.load(path, allow_pickle=False) as data:
        params = json.loads(str(data["parameters_json"]))
        vertices, faces, labels = scene_mesh(
            spec.kind, params, resolution=64, feature_data=data,
            return_feature_vertices=True)
        coefficients = np.asarray(data["curve_coefficients"])
        domains = np.asarray(data["curve_domains"], dtype=np.float64).reshape(-1, 2)
        kinds = (np.asarray(data["curve_kinds"], dtype=np.int64)
                 if "curve_kinds" in data else np.zeros(len(coefficients), dtype=np.int64))
        types = np.asarray(data["curve_types"], dtype=np.int64)
        feature_curves = {label: [] for label in range(1, 5)}
        for coefficient, domain, curve_kind, label in zip(coefficients, domains, kinds, types):
            turns = abs(float(domain[1]-domain[0]))/(2*np.pi)
            count = max(129, int(np.ceil(turns*192))+1)
            parameter = np.linspace(domain[0], domain[1], count)
            feature_curves[int(label)].append(
                evaluate_curve(coefficient, parameter, int(curve_kind)))
        special_points = np.asarray(data.get("sharp_vertices", []), dtype=np.float64).reshape(-1, 3)
        special_labels = np.asarray(data.get("sharp_vertex_types", []), dtype=np.int64).reshape(-1)
    source_vertices = source_faces = None
    if spec.kind == "line" and spec.include_source:
        source_vertices, source_faces = line_source_mesh(params, resolution=64)
    return dict(path=path, params=params, vertices=vertices, faces=faces, labels=labels,
                curves=feature_curves, special_points=special_points,
                special_labels=special_labels, source_vertices=source_vertices,
                source_faces=source_faces)


class FigureViewer(QtWidgets.QMainWindow):
    def __init__(self, dataset_root, output_dir, initial_key=None):
        super().__init__()
        self.spec = None
        self.dataset_root = Path(dataset_root).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.scene = None
        self.extents = None
        self.surface_color = "#A7B8C2"
        self.mesh_edge_actors = []
        self.surface_actor = None
        self.figure_items = {}
        self.setWindowTitle("VoxFeat-5 figure viewer")
        self.resize(1440, 920)
        self._build_ui()
        self._populate_tree(initial_key or FIGURE_TREE[0][1][0])

    def _build_ui(self):
        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        self.setCentralWidget(splitter)
        sidebar = QtWidgets.QWidget()
        sidebar.setMinimumWidth(430)
        layout = QtWidgets.QVBoxLayout(sidebar)
        layout.addWidget(QtWidgets.QLabel("<h2>VoxFeat-5 主页插图</h2>"))
        self.figure_tree = QtWidgets.QTreeWidget()
        self.figure_tree.setHeaderHidden(True)
        self.figure_tree.setMinimumHeight(280)
        self.figure_tree.currentItemChanged.connect(self.select_figure)
        layout.addWidget(self.figure_tree, 1)
        self.selected_title = QtWidgets.QLabel("请选择一张图")
        self.selected_title.setWordWrap(True)
        layout.addWidget(self.selected_title)
        self.selected_info = QtWidgets.QLabel()
        self.selected_info.setWordWrap(True)
        self.selected_info.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(self.selected_info)
        help_text = QtWidgets.QLabel(
            "<b>操作：</b>左键拖动旋转，滚轮缩放，中键拖动平移。"
            "先调好相机，再设置导出宽高；PNG只包含右侧三维视图。")
        help_text.setWordWrap(True)
        layout.addWidget(help_text)
        self.legend = QtWidgets.QLabel()
        self.legend.setWordWrap(True)
        self._update_legend()
        layout.addWidget(self.legend)
        render_group = QtWidgets.QGroupBox("图层与曲面颜色")
        render_layout = QtWidgets.QGridLayout(render_group)
        self.mesh_edges_check = QtWidgets.QCheckBox("显示普通网格边")
        self.mesh_edges_check.setChecked(True)
        self.mesh_edges_check.setToolTip("只隐藏三角网格边；五分类特征边和特殊点始终显示。")
        self.mesh_edges_check.toggled.connect(self.set_mesh_edges_visible)
        render_layout.addWidget(self.mesh_edges_check, 0, 0, 1, 2)
        self.surface_color_button = QtWidgets.QPushButton("选择曲面颜色…")
        self.surface_color_button.clicked.connect(self.choose_surface_color)
        render_layout.addWidget(self.surface_color_button, 1, 0)
        self.surface_color_value = QtWidgets.QLabel()
        self.surface_color_value.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        render_layout.addWidget(self.surface_color_value, 1, 1)
        self._update_surface_color_controls()
        layout.addWidget(render_group)
        size_group = QtWidgets.QGroupBox("导出截图尺寸")
        size_layout = QtWidgets.QGridLayout(size_group)
        self.width_spin = QtWidgets.QSpinBox()
        self.height_spin = QtWidgets.QSpinBox()
        for spin in (self.width_spin, self.height_spin):
            spin.setRange(320, 8000)
            spin.setSingleStep(10)
        self.width_spin.setValue(900)
        self.height_spin.setValue(700)
        size_layout.addWidget(QtWidgets.QLabel("宽度"), 0, 0)
        size_layout.addWidget(self.width_spin, 0, 1)
        size_layout.addWidget(QtWidgets.QLabel("高度"), 1, 0)
        size_layout.addWidget(self.height_spin, 1, 1)
        current_size = QtWidgets.QPushButton("使用当前三维窗口尺寸")
        current_size.clicked.connect(self.use_current_size)
        size_layout.addWidget(current_size, 2, 0, 1, 2)
        layout.addWidget(size_group)
        reset = QtWidgets.QPushButton("重置到该图默认视角")
        reset.clicked.connect(self.reset_camera)
        layout.addWidget(reset)
        import_camera = QtWidgets.QPushButton("导入相机参数 JSON…")
        import_camera.setToolTip(
            "恢复之前导出的完整 VTK 相机，包括位置、滚转、透视角和裁剪范围。")
        import_camera.clicked.connect(self.import_camera_parameters)
        layout.addWidget(import_camera)
        export = QtWidgets.QPushButton("导出 PNG + 相机 JSON…")
        export.setMinimumHeight(46)
        export.clicked.connect(self.export_figure)
        layout.addWidget(export)
        self.last_export = QtWidgets.QLabel("尚未导出")
        self.last_export.setWordWrap(True)
        self.last_export.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(self.last_export)
        layout.addStretch(1)
        splitter.addWidget(sidebar)
        self.plotter = QtInteractor(self)
        self.plotter.set_background("#FFFFFF")
        try:
            self.plotter.enable_anti_aliasing("ssaa")
        except Exception:
            pass
        splitter.addWidget(self.plotter.interactor)
        splitter.setSizes([470, 970])
        splitter.setStretchFactor(1, 1)
        self.statusBar().showMessage("调整视角后点击“导出 PNG + 相机 JSON”")

    def _populate_tree(self, initial_key):
        initial_item = None
        for group_title, keys in FIGURE_TREE:
            group = QtWidgets.QTreeWidgetItem([group_title])
            group.setFlags(group.flags() & ~QtCore.Qt.ItemIsSelectable)
            font = group.font(0)
            font.setBold(True)
            group.setFont(0, font)
            self.figure_tree.addTopLevelItem(group)
            for key in keys:
                spec = FIGURE_SPECS[key]
                short_title = spec.title.split("·", 1)[-1].strip()
                child = QtWidgets.QTreeWidgetItem(
                    [f"{short_title}  [{spec.filename}]"])
                child.setData(0, QtCore.Qt.UserRole, key)
                group.addChild(child)
                self.figure_items[key] = child
                if key == initial_key:
                    initial_item = child
        self.figure_tree.expandAll()
        if initial_item is not None:
            self.figure_tree.setCurrentItem(initial_item)

    def select_figure(self, current, _previous=None):
        if current is None:
            return
        key = current.data(0, QtCore.Qt.UserRole)
        if not key:
            return
        spec = FIGURE_SPECS[str(key)]
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            scene = _load_geometry(self.dataset_root, spec)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "加载失败", str(exc))
            self.statusBar().showMessage(f"加载失败：{exc}")
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.spec = spec
        self.scene = scene
        self.extents = None
        self.setWindowTitle(f"VoxFeat-5 figure viewer — {spec.title}")
        self.selected_title.setText(f"<h3>{spec.title}</h3>")
        note = f"<br>{spec.note}" if spec.note else ""
        self.selected_info.setText(
            f"<b>数据：</b><code>{spec.filename}</code>　"
            f"<b>kind：</b><code>{spec.kind}</code><br>"
            f"<b>默认视角：</b>{spec.azimuth:g}°, {spec.elevation:g}°{note}")
        self.width_spin.setValue(spec.width)
        self.height_spin.setValue(spec.height)
        self.last_export.setText("尚未导出当前图片")
        self.render_scene()

    def render_scene(self):
        if self.scene is None:
            return
        self.plotter.clear()
        self.plotter.set_background("#FFFFFF")
        self.mesh_edge_actors = []
        self.surface_actor = None
        scene = self.scene
        self.extents = add_labeled_geometry(
            self.plotter, scene["vertices"], scene["faces"], scene["labels"],
            source_vertices=scene["source_vertices"], source_faces=scene["source_faces"],
            closed_line=bool(scene["params"].get("closed", False)),
            feature_curves=scene["curves"], special_points=scene["special_points"],
            special_labels=scene["special_labels"],
            source_color="#CBD5E1", source_opacity=.24,
            source_edge_color="#64748B", source_line_width=1.,
            surface_color=self.surface_color, surface_opacity=.42,
            surface_show_edges=True, surface_edge_color="#9A7B18",
            surface_line_width=1., feature_line_width=5., special_point_size=19.)
        # add_labeled_geometry 中只有普通三角网格 actor 默认打开 edge visibility。
        # 因此先记录这些 actor，后续图层开关不会影响特征线和特殊点。
        for actor in self.plotter.renderer.actors.values():
            try:
                if actor.GetProperty().GetEdgeVisibility():
                    # 固定色半透明曲面不使用逐顶点光照。否则高密度网格的
                    # 微小法向差异会在放大或论文导出时形成条纹/摩尔纹。
                    actor.GetProperty().LightingOff()
                    self.mesh_edge_actors.append(actor)
            except AttributeError:
                continue
        if len(scene["faces"]) and self.mesh_edge_actors:
            # 若存在母体网格，它先于目标曲面加入；目标曲面始终是最后一个网格 actor。
            self.surface_actor = self.mesh_edge_actors[-1]
        self.set_mesh_edges_visible(self.mesh_edges_check.isChecked())
        self.reset_camera()

    def _update_legend(self):
        self.legend.setText(
            "<b>颜色：</b>"
            f"<span style='color:{self.surface_color}'>●</span> non_feature　"
            f"<span style='color:{CLASS_COLOR_HEX[1]}'>●</span> external　"
            f"<span style='color:{CLASS_COLOR_HEX[2]}'>●</span> internal　"
            f"<span style='color:{CLASS_COLOR_HEX[3]}'>●</span> line　"
            f"<span style='color:{CLASS_COLOR_HEX[4]}'>●</span> boundary")

    def _update_surface_color_controls(self):
        color = QtGui.QColor(self.surface_color)
        # 自动选择按钮文字颜色，浅色和深色曲面色都能看清十六进制值。
        luminance = .299*color.red()+.587*color.green()+.114*color.blue()
        text_color = "#111111" if luminance >= 145 else "#FFFFFF"
        self.surface_color_button.setStyleSheet(
            f"QPushButton {{ background-color: {self.surface_color}; "
            f"color: {text_color}; font-weight: 600; }}")
        self.surface_color_value.setText(self.surface_color)

    def choose_surface_color(self):
        color = QtWidgets.QColorDialog.getColor(
            QtGui.QColor(self.surface_color), self, "选择 non-feature 曲面颜色")
        if color.isValid():
            self.set_surface_color(color.name().upper())

    def set_surface_color(self, color_hex):
        color = QtGui.QColor(color_hex)
        if not color.isValid():
            return
        self.surface_color = color.name().upper()
        self._update_surface_color_controls()
        self._update_legend()
        if self.surface_actor is not None:
            self.surface_actor.GetProperty().SetColor(
                color.redF(), color.greenF(), color.blueF())
            self.plotter.render()
        self.statusBar().showMessage(
            f"当前 non-feature 曲面颜色：{self.surface_color}")

    def set_mesh_edges_visible(self, _checked=None):
        visible = self.mesh_edges_check.isChecked()
        for actor in self.mesh_edge_actors:
            actor.GetProperty().SetEdgeVisibility(visible)
        if self.mesh_edge_actors:
            self.plotter.render()
        self.statusBar().showMessage(
            "普通网格边已显示" if visible else "普通网格边已隐藏；特征边保持显示")

    def reset_camera(self):
        if self.extents is None or self.spec is None:
            return
        set_geometry_camera(self.plotter, self.extents, self.spec.azimuth, self.spec.elevation)
        self.plotter.render()

    def import_camera_parameters(self):
        default_path = self.output_dir
        if self.spec is not None:
            default_path = self.output_dir / f"{self.spec.key}.camera.json"
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "导入相机参数", str(default_path), "Camera JSON (*.camera.json *.json)")
        if not filename:
            return
        json_path = Path(filename)
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            figure_key = str(payload["figure"]["key"])
            camera_payload = payload["camera"]
            if figure_key not in self.figure_items:
                raise KeyError(f"未知插图 key：{figure_key}")

            if self.spec is None or self.spec.key != figure_key:
                self.figure_tree.setCurrentItem(self.figure_items[figure_key])
                QtWidgets.QApplication.processEvents()
            if self.spec is None or self.spec.key != figure_key:
                raise RuntimeError(f"无法切换到插图：{figure_key}")

            rendering = payload.get("rendering", {})
            self.set_surface_color(
                rendering.get("surface_color", self.surface_color))
            self.mesh_edges_check.setChecked(
                bool(rendering.get("mesh_edges_visible", False)))
            if "window_size" in payload:
                width, height = map(int, payload["window_size"])
                self.width_spin.setValue(width)
                self.height_spin.setValue(height)

            camera = self.plotter.camera
            camera.position = camera_payload["position"]
            camera.focal_point = camera_payload["focal_point"]
            camera.up = camera_payload["view_up"]
            camera.view_angle = float(camera_payload["view_angle"])
            camera.SetParallelProjection(
                bool(camera_payload.get("parallel_projection", False)))
            camera.parallel_scale = float(camera_payload["parallel_scale"])
            camera.clipping_range = camera_payload["clipping_range"]
            self.plotter.render()
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "导入失败", str(exc))
            self.statusBar().showMessage(f"相机参数导入失败：{exc}")
            return

        self.last_export.setText(f"<b>已导入相机参数：</b><br>{json_path}")
        self.statusBar().showMessage(
            f"已恢复 {figure_key} 的完整相机参数，可直接与原 PNG 对照")

    def use_current_size(self):
        self.width_spin.setValue(max(320, self.plotter.interactor.width()))
        self.height_spin.setValue(max(320, self.plotter.interactor.height()))

    def _camera_payload(self, image_path):
        camera = self.plotter.camera
        position = np.asarray(camera.position, dtype=np.float64)
        focal = np.asarray(camera.focal_point, dtype=np.float64)
        direction = position-focal
        distance = float(np.linalg.norm(direction))
        unit = direction/max(distance, 1e-12)
        return {
            "figure": asdict(self.spec),
            "nerve_root": str(NERVE_ROOT),
            "dataset_root": str(self.dataset_root),
            "scene_path": str(self.scene["path"]),
            "image_path": str(image_path),
            "window_size": [self.width_spin.value(), self.height_spin.value()],
            "rendering": {
                "surface_color": self.surface_color,
                "surface_opacity": .42,
                "mesh_edges_visible": self.mesh_edges_check.isChecked(),
                "mesh_edge_color": "#9A7B18",
            },
            "camera": {
                "position": position.tolist(), "focal_point": focal.tolist(),
                "view_up": list(map(float, camera.up)), "view_angle": float(camera.view_angle),
                "parallel_projection": bool(camera.parallel_projection),
                "parallel_scale": float(camera.parallel_scale),
                "clipping_range": list(map(float, camera.clipping_range)),
                "distance": distance,
                "azimuth": float(np.degrees(np.arctan2(unit[1], unit[0]))),
                "elevation": float(np.degrees(np.arctan2(unit[2], np.hypot(unit[0], unit[1])))),
            },
        }

    def export_figure(self):
        if self.spec is None or self.scene is None:
            QtWidgets.QMessageBox.information(self, "尚未选择", "请先在左侧列表选择一张图。")
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        default_path = self.output_dir / f"{self.spec.key}.png"
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "导出截图和相机参数", str(default_path), "PNG image (*.png)")
        if not filename:
            return
        image_path = Path(filename)
        if image_path.suffix.casefold() != ".png":
            image_path = image_path.with_suffix(".png")
        image_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.plotter.screenshot(
                image_path, transparent_background=False, return_img=False,
                window_size=(self.width_spin.value(), self.height_spin.value()))
            json_path = image_path.with_suffix(".camera.json")
            json_path.write_text(
                json.dumps(self._camera_payload(image_path), ensure_ascii=False, indent=2),
                encoding="utf-8")
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "导出失败", str(exc))
            self.statusBar().showMessage(f"导出失败：{exc}")
            return
        self.last_export.setText(f"<b>最近导出：</b><br>{image_path}<br>{json_path}")
        self.statusBar().showMessage(f"已导出 {image_path.name} 和 {json_path.name}")

    def closeEvent(self, event):
        self.plotter.close()
        event.accept()


def run_viewer():
    parser = argparse.ArgumentParser(description="交互选择、调整并导出 VoxFeat-5 主页插图")
    parser.add_argument("--nerve-root", type=Path, default=NERVE_ROOT,
                        help="NerVE-LoSF 主工程目录")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT,
                        help="VoxFeat-5 数据集根目录，内部应包含 train/")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT,
                        help="导出对话框的默认目录")
    parser.add_argument("--initial-figure", choices=sorted(FIGURE_SPECS),
                        default=FIGURE_TREE[0][1][0], help="启动时选中的图片")
    args = parser.parse_args()
    app = QtWidgets.QApplication.instance()
    if app is None:
        QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
        app = QtWidgets.QApplication(sys.argv[:1])
    app.setFont(QtGui.QFont("Microsoft YaHei", 9))
    viewer = FigureViewer(args.dataset_root, args.output_dir, args.initial_figure)
    viewer.show()
    return app.exec_()

