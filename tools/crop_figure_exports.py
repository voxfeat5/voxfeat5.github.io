"""裁剪交互查看器导出 PNG 的过量背景，并保留相机元数据。

原始图片不会被修改。脚本从图片四角估计背景色，以颜色差异定位几何内容，
再在内容边界外保留统一的安全边距。与 PNG 同名的相机 JSON 会复制到输出目录，
并新增 ``crop`` 字段记录裁剪框，便于追溯和复现。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def estimate_background(rgb: np.ndarray, corner_size: int = 8) -> np.ndarray:
    """使用四角像素的中位数估计纯色渲染背景。"""
    corners = np.concatenate([
        rgb[:corner_size, :corner_size].reshape(-1, 3),
        rgb[:corner_size, -corner_size:].reshape(-1, 3),
        rgb[-corner_size:, :corner_size].reshape(-1, 3),
        rgb[-corner_size:, -corner_size:].reshape(-1, 3),
    ])
    return np.median(corners, axis=0)


def content_box(rgb: np.ndarray, threshold: int) -> tuple[int, int, int, int]:
    """返回 PIL 风格的内容框 ``(left, top, right, bottom)``，右下边界不包含。"""
    height, width = rgb.shape[:2]
    background = estimate_background(rgb)
    difference = np.max(
        np.abs(rgb.astype(np.int16)-background.astype(np.int16)), axis=2)
    ys, xs = np.where(difference > threshold)
    if not len(xs):
        return 0, 0, width, height
    return int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)


def padded_box(box, padding_ratio, min_padding):
    """按内容较长边计算四周等宽的安全留白。"""
    left, top, right, bottom = box
    content_width, content_height = right-left, bottom-top
    padding = max(min_padding, round(max(content_width, content_height)*padding_ratio))
    return (left-padding, top-padding, right+padding, bottom+padding), padding


def crop_with_background(image, box, background):
    """裁剪时若安全边距超出原图，用估计的背景色补足而不是截断。"""
    left, top, right, bottom = box
    canvas = Image.new(
        "RGB", (right-left, bottom-top), tuple(map(int, background)))
    source_box = (
        max(0, left), max(0, top),
        min(image.width, right), min(image.height, bottom))
    canvas.paste(
        image.crop(source_box),
        (source_box[0]-left, source_box[1]-top))
    return canvas


def crop_exports(input_dir, output_dir, threshold, padding_ratio, min_padding):
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for image_path in sorted(input_dir.glob("*.png")):
        image = Image.open(image_path).convert("RGB")
        rgb = np.asarray(image)
        background = estimate_background(rgb)
        detected = content_box(rgb, threshold)
        crop_box, padding = padded_box(
            detected, padding_ratio, min_padding)
        cropped = crop_with_background(image, crop_box, background)
        output_path = output_dir/image_path.name
        cropped.save(output_path, optimize=True)

        metadata_path = image_path.with_suffix(".camera.json")
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["source_image_path"] = str(image_path.resolve())
            metadata["image_path"] = str(output_path.resolve())
            metadata["crop"] = {
                "original_size": list(image.size),
                "detected_content_box": list(detected),
                "crop_box": list(crop_box),
                "cropped_size": list(cropped.size),
                "threshold": threshold,
                "padding": padding,
            }
            (output_dir/metadata_path.name).write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

        original_area = image.width*image.height
        retained = cropped.width*cropped.height/original_area
        rows.append((image_path.name, image.size, cropped.size, retained))
    return rows


def main():
    parser = argparse.ArgumentParser(description="裁剪 VoxFeat-5 插图的过量背景")
    parser.add_argument(
        "--input-dir", type=Path,
        default=Path(__file__).resolve().parents[1]/"output"/"figure_exports")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--threshold", type=int, default=7,
                        help="像素与背景的最大通道差异阈值")
    parser.add_argument("--padding-ratio", type=float, default=.04,
                        help="安全边距占内容较长边的比例")
    parser.add_argument("--min-padding", type=int, default=16,
                        help="最小安全边距，单位为像素")
    args = parser.parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = ((args.output_dir or input_dir/"cropped").resolve())
    rows = crop_exports(
        input_dir, output_dir, args.threshold,
        args.padding_ratio, args.min_padding)
    for name, old_size, new_size, retained in rows:
        print(
            f"{name:<48} {old_size[0]:4d}x{old_size[1]:-4d} -> "
            f"{new_size[0]:4d}x{new_size[1]:-4d}  retained={retained:6.1%}")
    print(f"\nCropped {len(rows)} images into {output_dir}")


if __name__ == "__main__":
    main()
