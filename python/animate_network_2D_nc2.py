#!/usr/bin/env python3
"""
Animate 2D nc=2 self-organization percolation growth (left-to-right) paired with
the matching-color p(t) time series below, styled after Figure 1
(bond_L1024_ftmin_frontier_y.pdf) without frontier lines.
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np


MAGIC_NETG = 0x4E455447


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    s = value.strip().lstrip("#")
    if len(s) != 6:
        raise ValueError(f"Expected #RRGGBB hex color, got {value!r}")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def read_compact_bin_2d(path: Path, L: int) -> dict[str, np.ndarray | int]:
    with path.open("rb") as f:
        magic, n_sites, n_edges = struct.unpack("<IQQ", f.read(20))
        if magic != MAGIC_NETG:
            raise ValueError(f"Invalid magic {hex(magic)} in {path}")
        pos_flat = np.fromfile(f, dtype=np.uint64, count=n_sites)
        species = np.fromfile(f, dtype=np.uint8, count=n_sites)
        activation_time = np.fromfile(f, dtype=np.uint32, count=n_sites)

    occ = species > 0
    pos_occ = pos_flat[occ]
    z = (pos_occ // np.uint64(L)).astype(np.int32)
    x = (pos_occ % np.uint64(L)).astype(np.int32)
    sp = species[occ]
    at = activation_time[occ]
    return {
        "N": int(n_sites),
        "E": int(n_edges),
        "H": int(n_sites // L),
        "x": x,
        "z": z,
        "species": sp,
        "activation_time": at,
    }


def load_species_pt_series(json_path: Path) -> tuple[dict[int, tuple[np.ndarray, np.ndarray, float | None]], dict]:
    with json_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    series_by_color: dict[int, tuple[np.ndarray, np.ndarray, float | None]] = {}
    results = payload.get("results", {})
    for row in results.values():
        dat = row.get("data", row)
        col = dat.get("color")
        if col is None:
            continue
        t_arr = np.asarray(dat.get("time", []), dtype=np.float64)
        p_arr = np.asarray(dat.get("pt", []), dtype=np.float64)
        nt_raw = dat.get("nt", [])
        t_die: float | None = None
        if nt_raw:
            nt_arr = np.asarray(nt_raw, dtype=np.float64)
            dead_idx = np.where(nt_arr <= 0)[0]
            if dead_idx.size > 0:
                stop_i = int(dead_idx[0])
                t_die = float(t_arr[stop_i])
                t_arr = t_arr[: stop_i + 1]
                p_arr = p_arr[: stop_i + 1]
        series_by_color[int(col)] = (t_arr, p_arr, t_die)

    if not series_by_color:
        raise ValueError(f"No color time series found in {json_path}")
    return series_by_color, payload.get("meta", {})


def render_animation(
    bin_path: Path,
    json_path: Path,
    output_mp4: Path,
    *,
    L: int = 1024,
    height_limit: int = 3072,
    num_frames: int = 360,
    fps: int = 24,
    hold_seconds: float = 2.0,
    color1: str = "#4682b4",
    color2: str = "#b83a2c",
    pc: float = 0.50,
    dpi: int = 120,
    save_previews: bool = True,
) -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found in PATH")

    net = read_compact_bin_2d(bin_path, L=L)
    series_by_color, meta = load_species_pt_series(json_path)

    x_all = net["x"]
    z_all = net["z"]
    sp_all = net["species"]
    at_all = net["activation_time"]

    mask_h = z_all < height_limit
    x_h = x_all[mask_h]
    z_h = z_all[mask_h]
    sp_h = sp_all[mask_h]
    at_h = at_all[mask_h]

    order = np.argsort(at_h, kind="mergesort")
    x_sorted = x_h[order]
    z_sorted = z_h[order]
    sp_sorted = sp_h[order]
    at_sorted = at_h[order]

    t_end = int(at_sorted[-1])
    frame_times = np.linspace(0, t_end, num_frames, dtype=np.float64)
    frame_times[-1] = float(t_end)

    t1, p1, t1_die = series_by_color[1]
    t2, p2, t2_die = series_by_color[2]
    m1 = t1 <= t_end
    m2 = t2 <= t_end
    t1, p1 = t1[m1], p1[m1]
    t2, p2 = t2[m2], p2[m2]

    min_p = float(min(p1.min(), p2.min()))
    max_p = float(max(p1.max(), p2.max()))
    y_min = max(0.0, min(0.44, min_p - 0.02))
    y_max = min(1.0, max_p + 0.04)

    # RGB canvas: (height=L=1024, width=height_limit=3072, 3) for left-to-right growth
    rgb = np.full((L, height_limit, 3), 255, dtype=np.uint8)
    lut = np.array(
        [
            [255, 255, 255],
            list(hex_to_rgb(color1)),
            list(hex_to_rgb(color2)),
        ],
        dtype=np.uint8,
    )

    # Figure matching Figure 1 layout (even pixel dimensions for libx264)
    figsize = (16.0, 9.0)  # at dpi=120 -> 1920x1080
    fig = plt.figure(figsize=figsize, dpi=dpi, facecolor="white")
    left = 0.08
    right = 0.96
    width = right - left
    bottom_b = 0.10
    height_b = 0.32
    bottom_a = 0.52
    height_a = 0.40
    ax_a = fig.add_axes([left, bottom_a, width, height_a])
    ax_b = fig.add_axes([left, bottom_b, width, height_b])

    fs_title = 20.0
    fs_labels = 22.0
    fs_ticks = 18.0
    tick_width = 2.0
    slate = "#263238"

    im_artist = ax_a.imshow(
        rgb,
        origin="lower",
        extent=[0, height_limit, 0, L],
        interpolation="nearest",
        aspect="equal",
    )
    ax_a.set_xlim(0, height_limit)
    ax_a.set_ylim(0, L)
    ax_a.set_xticks(np.arange(0, height_limit + 1, L))
    ax_a.set_yticks([0, L // 2, L])
    ax_a.xaxis.set_minor_locator(MultipleLocator(L // 4))
    ax_a.yaxis.set_minor_locator(MultipleLocator(L // 4))
    ax_a.set_title(r"(a) Cluster growth", fontsize=fs_title, color=slate, loc="left", pad=10)
    ax_a.set_xlabel(r"$x$", fontsize=fs_labels, color=slate)
    ax_a.set_ylabel(r"$y$", fontsize=fs_labels, color=slate)
    ax_a.tick_params(
        axis="both", which="major", direction="in", top=True, right=True,
        length=10, width=tick_width, labelsize=fs_ticks, pad=8, colors=slate,
    )
    ax_a.tick_params(
        axis="both", which="minor", direction="in", top=True, right=True,
        length=5, width=1.4, colors=slate,
    )
    for spine in ax_a.spines.values():
        spine.set_linewidth(tick_width)
        spine.set_color(slate)
        spine.set_zorder(10)

    ax_b.axhline(pc, color="#000000", linestyle=":", lw=1.8, zorder=2)
    (line1,) = ax_b.plot([], [], color=color1, lw=1.6, linestyle="-", label="Species 1", zorder=3)
    (line2,) = ax_b.plot([], [], color=color2, lw=1.6, linestyle="-", label="Species 2", zorder=3)
    (die1_mk,) = ax_b.plot([], [], marker="x", markersize=9, markeredgewidth=2.2, color=color1, linestyle="None", zorder=5)
    (die2_mk,) = ax_b.plot([], [], marker="x", markersize=9, markeredgewidth=2.2, color=color2, linestyle="None", zorder=5)
    ax_b.set_xlim(0, t_end)
    ax_b.set_ylim(y_min, y_max)
    x_step = 2000 if t_end >= 4000 else 1000
    ax_b.set_xticks(np.arange(0, t_end + 1, x_step))
    ax_b.xaxis.set_minor_locator(MultipleLocator(500))
    ax_b.yaxis.set_minor_locator(MultipleLocator(0.05))
    ax_b.set_title(r"(b) Occupation probability", fontsize=fs_title, color=slate, loc="left", pad=10)
    ax_b.set_xlabel(r"$t$", fontsize=fs_labels, color=slate)
    ax_b.set_ylabel(r"$p(t)$", fontsize=fs_labels, color=slate)
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none", fontsize=14)
    ax_b.tick_params(
        axis="both", which="major", direction="in", top=True, right=True,
        length=10, width=tick_width, labelsize=fs_ticks, pad=8, colors=slate,
    )
    ax_b.tick_params(
        axis="both", which="minor", direction="in", top=True, right=True,
        length=5, width=1.4, colors=slate,
    )
    for spine in ax_b.spines.values():
        spine.set_linewidth(tick_width)
        spine.set_color(slate)
        spine.set_zorder(10)

    fig.canvas.draw()
    pos_a = ax_a.get_position()
    pos_b = ax_b.get_position()
    ax_b.set_position([pos_a.x0, pos_b.y0, pos_a.width, pos_b.height])
    fig.canvas.draw()

    canvas_w, canvas_h = fig.canvas.get_width_height()
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    vf = "format=yuv420p"
    if hold_seconds > 0:
        vf = f"tpad=stop_mode=clone:stop_duration={hold_seconds:.3f},{vf}"

    cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{canvas_w}x{canvas_h}",
        "-pix_fmt", "rgba",
        "-r", str(fps),
        "-i", "-",
        "-vf", vf,
        "-c:v", "libx264",
        "-crf", "18",
        "-preset", "slow",
        str(output_mp4),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    prev_site_idx = 0
    n_sites_h = at_sorted.size
    mid_idx = num_frames // 2

    for f_idx, t_cut in enumerate(frame_times):
        t_int = int(round(t_cut))
        next_site_idx = int(np.searchsorted(at_sorted, t_int, side="right"))
        if next_site_idx > prev_site_idx:
            ys = x_sorted[prev_site_idx:next_site_idx]
            xs = z_sorted[prev_site_idx:next_site_idx]
            sps = sp_sorted[prev_site_idx:next_site_idx]
            rgb[ys, xs] = lut[sps]
            prev_site_idx = next_site_idx

        im_artist.set_data(rgb)

        i1 = int(np.searchsorted(t1, t_cut, side="right"))
        i2 = int(np.searchsorted(t2, t_cut, side="right"))
        line1.set_data(t1[:i1], p1[:i1])
        line2.set_data(t2[:i2], p2[:i2])
        if t1_die is not None and t_cut >= t1_die and t1.size > 0:
            die1_mk.set_data([t1[-1]], [p1[-1]])
        if t2_die is not None and t_cut >= t2_die and t2.size > 0:
            die2_mk.set_data([t2[-1]], [p2[-1]])

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        proc.stdin.write(buf.tobytes())

        if save_previews and f_idx in (mid_idx, num_frames - 1):
            tag = "mid" if f_idx == mid_idx else "final"
            preview_path = output_mp4.with_name(f"{output_mp4.stem}_{tag}.png")
            fig.savefig(preview_path, facecolor="white", dpi=dpi)

    proc.stdin.flush()
    proc.stdin.close()
    proc.stdin = None
    stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {stderr_bytes.decode(errors='replace')}")

    plt.close(fig)
    print(f"[done] {output_mp4} (t_end={t_end}, sites_drawn={prev_site_idx}/{n_sites_h})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Animate 2D nc=2 SOP growth + p(t)")
    parser.add_argument("--bin", type=Path, required=True, help="Path to .bin network file")
    parser.add_argument("--json", type=Path, required=True, help="Path to .json time series file")
    parser.add_argument("--output", type=Path, required=True, help="Output .mp4 path")
    parser.add_argument("--L", type=int, default=1024)
    parser.add_argument("--height-limit", type=int, default=3072)
    parser.add_argument("--num-frames", type=int, default=360)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--hold-seconds", type=float, default=2.0)
    parser.add_argument("--color1", default="#4682b4")
    parser.add_argument("--color2", default="#b83a2c")
    parser.add_argument("--pc", type=float, default=0.50)
    parser.add_argument("--dpi", type=int, default=120)
    args = parser.parse_args()

    render_animation(
        args.bin,
        args.json,
        args.output,
        L=args.L,
        height_limit=args.height_limit,
        num_frames=args.num_frames,
        fps=args.fps,
        hold_seconds=args.hold_seconds,
        color1=args.color1,
        color2=args.color2,
        pc=args.pc,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
