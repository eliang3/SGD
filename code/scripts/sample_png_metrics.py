#!/usr/bin/env python3
"""
Estimate barrier-safety metrics directly from generated Maze2D sample PNGs.

The training renderer saves only images, not the sampled trajectories. This
script extracts the colored trajectory pixels from those images and maps them
back to Maze2D-large coordinates, so the numbers are approximate visual metrics.
For exact metrics, regenerate samples from the checkpoint and save tensors.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import struct
import zlib


DEFAULT_GROUPS = {
    "early": {
        # v2 has 20k snapshots; the other three methods save sample PNGs every 50k.
        "cfm": "logs/maze2d-large-v1/cfm/H384_T256/sample-50000-0.png",
        "safe_cfm_v1": "logs/maze2d-large-v1/safe_cfm/H384_T256/sample-50000-0.png",
        "safegd_v2": "logs/maze2d-large-v1/safegd_cfm_v2/H384_T256/sample-20000-0.png",
        "ablation": "logs/maze2d-large-v1/ablation_cfm/H384_T256/sample-50000-0.png",
    },
    "latest": {
        "cfm": "logs/maze2d-large-v1/cfm/H384_T256/sample-700000-0.png",
        "safe_cfm_v1": "logs/maze2d-large-v1/safe_cfm/H384_T256/sample-950000-0.png",
        "safegd_v2": "logs/maze2d-large-v1/safegd_cfm_v2/H384_T256/sample-180000-0.png",
        "ablation": "logs/maze2d-large-v1/ablation_cfm/H384_T256/sample-950000-0.png",
    },
}


def paeth(left: int, up: int, up_left: int) -> int:
    pred = left + up - up_left
    dist_left = abs(pred - left)
    dist_up = abs(pred - up)
    dist_up_left = abs(pred - up_left)
    if dist_left <= dist_up and dist_left <= dist_up_left:
        return left
    if dist_up <= dist_up_left:
        return up
    return up_left


def read_png(path: Path) -> tuple[int, int, int, bytearray]:
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a PNG file")

    pos = 8
    width = height = bit_depth = color_type = None
    idat_chunks = []

    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        pos += 4
        chunk_type = data[pos : pos + 4]
        pos += 4
        chunk = data[pos : pos + length]
        pos += length
        pos += 4  # CRC

        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, _, _, interlace = struct.unpack(">IIBBBBB", chunk)
            if bit_depth != 8 or interlace != 0:
                raise ValueError(f"Unsupported PNG format in {path}: bit_depth={bit_depth}, interlace={interlace}")
        elif chunk_type == b"IDAT":
            idat_chunks.append(chunk)
        elif chunk_type == b"IEND":
            break

    channels_by_type = {2: 3, 6: 4}
    channels = channels_by_type.get(color_type)
    if channels is None:
        raise ValueError(f"Unsupported PNG color type in {path}: {color_type}")

    raw = zlib.decompress(b"".join(idat_chunks))
    stride = width * channels
    pixels = bytearray(height * stride)
    previous = bytearray(stride)
    raw_pos = 0

    for row in range(height):
        filter_type = raw[raw_pos]
        raw_pos += 1
        scanline = bytearray(raw[raw_pos : raw_pos + stride])
        raw_pos += stride

        if filter_type == 1:
            for idx in range(channels, stride):
                scanline[idx] = (scanline[idx] + scanline[idx - channels]) & 255
        elif filter_type == 2:
            for idx in range(stride):
                scanline[idx] = (scanline[idx] + previous[idx]) & 255
        elif filter_type == 3:
            for idx in range(stride):
                left = scanline[idx - channels] if idx >= channels else 0
                scanline[idx] = (scanline[idx] + ((left + previous[idx]) >> 1)) & 255
        elif filter_type == 4:
            for idx in range(stride):
                left = scanline[idx - channels] if idx >= channels else 0
                up = previous[idx]
                up_left = previous[idx - channels] if idx >= channels else 0
                scanline[idx] = (scanline[idx] + paeth(left, up, up_left)) & 255
        elif filter_type != 0:
            raise ValueError(f"Unsupported PNG filter {filter_type} in {path}")

        pixels[row * stride : (row + 1) * stride] = scanline
        previous = scanline

    return width, height, channels, pixels


def mean_std(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return mean, math.sqrt(variance)


def analyze_image(path: Path, ncol: int = 5, nrow: int = 2) -> dict:
    width, height, channels, pixels = read_png(path)
    stride = width * channels
    tile_width = width // ncol
    tile_height = height // nrow
    per_sample = []

    for tile_row in range(nrow):
        for tile_col in range(ncol):
            x_start = tile_col * tile_width
            x_end = (tile_col + 1) * tile_width
            y_start = tile_row * tile_height
            y_end = (tile_row + 1) * tile_height

            left, right = width, -1
            top, bottom = height, -1
            for y_coord in range(y_start, y_end):
                row_base = y_coord * stride
                for x_coord in range(x_start, x_end):
                    idx = row_base + x_coord * channels
                    red, green, blue = pixels[idx], pixels[idx + 1], pixels[idx + 2]
                    is_wall_gray = (
                        abs(red - green) < 4
                        and abs(green - blue) < 4
                        and 70 < red < 190
                    )
                    if is_wall_gray:
                        left = min(left, x_coord)
                        right = max(right, x_coord)
                        top = min(top, y_coord)
                        bottom = max(bottom, y_coord)

            if right <= left or bottom <= top:
                per_sample.append(None)
                continue

            bs1_min = float("inf")
            bs2_min = float("inf")
            colored_pixels = 0
            for y_coord in range(top, bottom + 1):
                row_base = y_coord * stride
                y_norm = (y_coord - top) / (bottom - top)
                maze_y = y_norm * 9.0 - 0.7
                dy1 = maze_y - 4.8
                dy2 = maze_y - 1.8

                for x_coord in range(left, right + 1):
                    idx = row_base + x_coord * channels
                    red, green, blue = pixels[idx], pixels[idx + 1], pixels[idx + 2]
                    max_channel = max(red, green, blue)
                    min_channel = min(red, green, blue)
                    saturation = max_channel - min_channel

                    # The trajectory is the jet-colored scatter. Walls are gray,
                    # corridors/background are white, and the black under-line is
                    # intentionally ignored so marker radius dominates less.
                    is_trajectory_pixel = saturation > 35 and 60 < max_channel < 254
                    if not is_trajectory_pixel:
                        continue

                    x_norm = (x_coord - left) / (right - left)
                    maze_x = x_norm * 12.0 - 0.7
                    dx1 = maze_x - 5.6
                    dx2 = maze_x - 5.1
                    bs1 = dy1 * dy1 + dx1 * dx1 - 1.0
                    bs2 = dy2**4 + dx2**4 - 1.0

                    bs1_min = min(bs1_min, bs1)
                    bs2_min = min(bs2_min, bs2)
                    colored_pixels += 1

            if colored_pixels == 0:
                per_sample.append(None)
            else:
                per_sample.append(
                    {
                        "bs1_min": bs1_min,
                        "bs2_min": bs2_min,
                        "colored_pixels": colored_pixels,
                    }
                )

    valid = [sample for sample in per_sample if sample is not None]
    if not valid:
        raise ValueError(f"No trajectory pixels found in {path}")

    bs1_values = [sample["bs1_min"] for sample in valid]
    bs2_values = [sample["bs2_min"] for sample in valid]
    bs1_mean, bs1_std = mean_std(bs1_values)
    bs2_mean, bs2_std = mean_std(bs2_values)

    return {
        "path": path,
        "count": len(valid),
        "safe_count": sum(1 for bs1, bs2 in zip(bs1_values, bs2_values) if bs1 >= 0 and bs2 >= 0),
        "bs1_mean": bs1_mean,
        "bs1_std": bs1_std,
        "bs1_min": min(bs1_values),
        "bs2_mean": bs2_mean,
        "bs2_std": bs2_std,
        "bs2_min": min(bs2_values),
        "per_sample": per_sample,
    }


def parse_custom_images(items: list[str]) -> dict[str, str]:
    images = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--image must be label=path, got: {item}")
        label, path = item.split("=", 1)
        images[label] = path
    return images


def print_group(title: str, images: dict[str, str], root: Path, show_per_sample: bool) -> None:
    print(f"\n### {title}")
    print("| Method | Safe / 10 | BS1 mean +/- std [min] | BS2 mean +/- std [min] | PNG |")
    print("|---|---:|---:|---:|---|")
    for method, rel_path in images.items():
        path = Path(rel_path)
        if not path.is_absolute():
            path = root / rel_path
        metrics = analyze_image(path)
        display_path = path.relative_to(root) if path.is_relative_to(root) else path
        print(
            f"| {method} | {metrics['safe_count']}/{metrics['count']} | "
            f"{metrics['bs1_mean']:.3f} +/- {metrics['bs1_std']:.3f} [{metrics['bs1_min']:.3f}] | "
            f"{metrics['bs2_mean']:.3f} +/- {metrics['bs2_std']:.3f} [{metrics['bs2_min']:.3f}] | "
            f"{display_path} |"
        )
        if show_per_sample:
            pairs = []
            for index, sample in enumerate(metrics["per_sample"], start=1):
                if sample is None:
                    continue
                pairs.append(f"{index}:{sample['bs1_min']:.2f}/{sample['bs2_min']:.2f}")
            print("  per-sample BS1/BS2:", " ".join(pairs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root for relative paths.")
    parser.add_argument("--group", choices=["early", "latest", "all"], default="all")
    parser.add_argument("--image", action="append", default=[], help="Custom label=path image. Overrides --group.")
    parser.add_argument("--per-sample", action="store_true", help="Print per-trajectory BS1/BS2 values.")
    args = parser.parse_args()

    if args.image:
        print_group("custom", parse_custom_images(args.image), args.root, args.per_sample)
        return

    groups = DEFAULT_GROUPS if args.group == "all" else {args.group: DEFAULT_GROUPS[args.group]}
    for group_name, images in groups.items():
        print_group(group_name, images, args.root, args.per_sample)


if __name__ == "__main__":
    main()
