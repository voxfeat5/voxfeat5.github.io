# VoxFeat-5 主页插图交互导出

在 VS Code 的“运行和调试”面板启动：

```text
VoxFeat-5 figure viewer
```

也可以直接运行：

```powershell
F:\anaconda3\envs\NerVE\python.exe tools\figure_viewers\view_dataset_figures.py
```

## 图片列表

左侧使用树形列表组织全部图片：

- `Introduction · overview`：首页首图的三个子图。
- `smooth`、`crease`、`cusps`、`saddle`、`corner`、`cylinder`、`cone`、`cuboid`：各自的数据样例。
- `internal`：8 个中轴面子类。
- `line`：13 个中轴线子类。

点击任意叶子条目后，右侧立即重新加载并渲染对应数据。

## 操作与导出

- 左键拖动：旋转。
- 鼠标滚轮：缩放。
- 中键拖动：平移。
- 左侧宽度和高度：最终 PNG 的像素尺寸。
- “重置到该图默认视角”：恢复当前条目的初始视角。
- “导出 PNG + 相机 JSON”：导出当前选中的图片。

默认导出目录为：

```text
output/figure_exports
```

每次会同时保存 PNG 和 `.camera.json`。JSON 包含相机位置、焦点、朝上方向、
缩放、窗口尺寸及 azimuth/elevation，后续用于复现网页 SVG/PDF 矢量素材。

查看器位于网站工程，但复用 NerVE-LoSF 的几何生成和配色代码。默认路径：

```text
E:/coding/python/SurfaceReconstruction/NerVE-LoSF
```

如果换电脑，可通过 `--nerve-root` 修改；数据集位置可通过 `--dataset-root` 修改。

