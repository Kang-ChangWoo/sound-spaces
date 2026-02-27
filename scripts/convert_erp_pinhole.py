#!/usr/bin/env python3
"""Convert between ERP (equirectangular) and Pinhole projections.

Generates cropped / embedded versions for fair model comparison:
  - ERP  -> Pinhole : gnomonic reprojection (extract pinhole-equivalent FoV)
  - Pinhole -> ERP  : embed pinhole view into equirectangular space

Both conversions are produced at native resolution AND 256x512 (model input).

ERP coordinate convention (from habitat-sim equirectangular.frag):
    phi   = u * 2pi / W                     longitude  [0, 2pi]
    theta = (H - 1 - v) * pi / H            colatitude [0, pi]
    dir   = (-sin(phi)*sin(theta), -cos(theta), cos(phi)*sin(theta))
  Center pixel -> direction (0, 0, -1) = forward along -z (OpenGL).

Usage:
    # Single scene
    python scripts/convert_erp_pinhole.py --scenes 17DRP5sb8fy

    # All scenes, 8 workers
    python scripts/convert_erp_pinhole.py --workers 8
"""

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

# ── Fixed camera parameters ──────────────────────────────────────────────────
ERP_W, ERP_H = 1024, 512          # equirectangular resolution
PIN_W, PIN_H = 1280, 720          # pinhole resolution
HFOV_DEG = 90.0                   # pinhole horizontal FOV (CameraSensor.h:17)
MODEL_H, MODEL_W = 256, 512       # model input size (soundspaces.yaml)

# Derived pinhole intrinsics (square pixels)
FX = float(PIN_W / (2.0 * np.tan(np.radians(HFOV_DEG / 2.0))))  # 640.0
FX = round(FX, 10)  # clean up float noise (tan(45°) ≈ 1.0)
FY = FX                                                          # 640.0
CX = PIN_W / 2.0                                            # 640.0
CY = PIN_H / 2.0                                            # 360.0

# Global mapping tables – populated by worker_init / main thread
_maps: dict = {}


# ── Intrinsics helpers ───────────────────────────────────────────────────────

def _pinhole_intrinsics_dict() -> dict:
    vfov = float(np.degrees(2.0 * np.arctan(PIN_H / (2.0 * FY))))
    return {
        "K": [[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]],
        "fx": FX, "fy": FY, "cx": CX, "cy": CY,
        "hfov_deg": HFOV_DEG,
        "vfov_deg": round(vfov, 4),
        "width": PIN_W,
        "height": PIN_H,
    }


def _erp_intrinsics_dict() -> dict:
    return {
        "projection": "equirectangular",
        "width": ERP_W,
        "height": ERP_H,
        "hfov_deg": 360.0,
        "vfov_deg": 180.0,
        "h_angular_resolution_deg": round(360.0 / ERP_W, 6),
        "v_angular_resolution_deg": round(180.0 / ERP_H, 6),
    }


# ── Mapping-table builders ───────────────────────────────────────────────────

def _build_erp2pin(out_w: int, out_h: int,
                   fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Return (2, out_h, out_w) float64 – ERP pixel coords for each pinhole pixel."""
    u_p, v_p = np.meshgrid(
        np.arange(out_w, dtype=np.float64),
        np.arange(out_h, dtype=np.float64),
    )
    # Camera-space ray for each pinhole pixel
    dx = (u_p - cx) / fx
    dy = -(v_p - cy) / fy          # image-y is flipped vs camera-y
    dz = -np.ones_like(dx)         # forward = -z
    norm = np.sqrt(dx * dx + dy * dy + dz * dz)
    dx /= norm; dy /= norm; dz /= norm

    # Spherical coords
    theta = np.arccos(np.clip(-dy, -1.0, 1.0))            # colatitude
    phi = np.arctan2(-dx, dz) % (2.0 * np.pi)             # longitude

    # -> ERP pixel
    u_erp = phi * ERP_W / (2.0 * np.pi)
    v_erp = (ERP_H - 1) - theta * ERP_H / np.pi
    return np.array([v_erp, u_erp])                        # row, col order


def _build_pin2erp(erp_w: int, erp_h: int,
                   fx: float, fy: float, cx: float, cy: float):
    """Return ((2, erp_h, erp_w) coords, (erp_h, erp_w) bool mask)."""
    u_e, v_e = np.meshgrid(
        np.arange(erp_w, dtype=np.float64),
        np.arange(erp_h, dtype=np.float64),
    )
    phi = u_e * 2.0 * np.pi / erp_w
    theta = (erp_h - 1 - v_e) * np.pi / erp_h

    dx = -np.sin(phi) * np.sin(theta)
    dy = -np.cos(theta)
    dz = np.cos(phi) * np.sin(theta)

    valid = dz < 0                                         # in front of camera
    neg_dz = np.where(valid, -dz, 1.0)                    # safe divisor

    u_pin = fx * dx / neg_dz + cx
    v_pin = cy - fy * dy / neg_dz
    # Use <= PIN_W-1 (not < PIN_W) so nearest-neighbor rounding stays in bounds
    valid &= ((u_pin >= 0) & (u_pin <= PIN_W - 1) &
              (v_pin >= 0) & (v_pin <= PIN_H - 1))

    return np.array([v_pin, u_pin]), valid


def build_all_maps() -> dict:
    """Precompute the four mapping tables (called once, reused for every image)."""
    maps: dict = {}

    # Native ERP -> Pinhole  (1280x720)
    maps["e2p"] = _build_erp2pin(PIN_W, PIN_H, FX, FY, CX, CY)

    # 256x512 ERP -> Pinhole (scaled intrinsics keep same FoV)
    sx = MODEL_W / PIN_W      # 512 / 1280 = 0.4
    sy = MODEL_H / PIN_H      # 256 / 720  ~ 0.3556
    maps["e2p_s"] = _build_erp2pin(MODEL_W, MODEL_H,
                                    FX * sx, FY * sy, CX * sx, CY * sy)

    # Native Pinhole -> ERP  (1024x512)
    maps["p2e"], maps["p2e_m"] = _build_pin2erp(ERP_W, ERP_H, FX, FY, CX, CY)

    # 256x512 Pinhole -> ERP
    maps["p2e_s"], maps["p2e_s_m"] = _build_pin2erp(MODEL_W, MODEL_H,
                                                      FX, FY, CX, CY)
    return maps


# ── Remapping utility ────────────────────────────────────────────────────────

def _remap(img: np.ndarray, coords: np.ndarray,
           order: int = 1, fill: float = 0) -> np.ndarray:
    """Remap *img* using precomputed *coords* (2, H_out, W_out)."""
    if img.ndim == 3:
        return np.stack([
            map_coordinates(img[:, :, c], coords,
                            order=order, mode="constant", cval=fill)
            for c in range(img.shape[2])
        ], axis=-1)
    return map_coordinates(img, coords, order=order, mode="constant", cval=fill)


# ── Depth visualisation helper ───────────────────────────────────────────────

def _depth_vis(depth: np.ndarray, max_depth: float = 10.0) -> np.ndarray:
    """Normalise depth to 0-255 uint8; NaN / 0 -> black."""
    d = depth.copy()
    invalid = np.isnan(d) | (d <= 0)
    d = np.clip(d / max_depth, 0.0, 1.0) * 255.0
    d[invalid] = 0
    return d.astype(np.uint8)


# ── Per-scene worker ─────────────────────────────────────────────────────────

def _worker_init(maps: dict):
    global _maps
    _maps = maps


def process_scene(scene_path_str: str) -> None:
    scene = Path(scene_path_str)
    name = scene.name
    m = _maps

    # ── 0.  Save camera intrinsics ───────────────────────────────────────
    intrinsics = {"pinhole": _pinhole_intrinsics_dict(),
                  "erp": _erp_intrinsics_dict()}
    (scene / "camera_intrinsics.json").write_text(
        json.dumps(intrinsics, indent=2) + "\n")

    # ── 1.  Discover image indices ───────────────────────────────────────
    erp_rgb_dir = scene / "erp_rgb"
    if not erp_rgb_dir.is_dir():
        print(f"[SKIP] {name}: no erp_rgb/")
        return
    indices = sorted(
        int(p.stem.split("_")[1]) for p in erp_rgb_dir.glob("erp_*.png")
    )
    if not indices:
        print(f"[SKIP] {name}: empty erp_rgb/")
        return

    # ── 2.  Create output directories ────────────────────────────────────
    dir_keys = [
        "erp2pinhole_rgb", "erp2pinhole_depth", "erp2pinhole_semantic",
        "erp2pinhole_rgb_256x512", "erp2pinhole_depth_256x512",
        "pinhole2erp_rgb", "pinhole2erp_depth",
        "pinhole2erp_rgb_256x512", "pinhole2erp_depth_256x512",
    ]
    od = {}
    for k in dir_keys:
        d = scene / k
        d.mkdir(exist_ok=True)
        od[k] = d

    t0 = time.time()
    print(f"[START] {name}  ({len(indices)} images)", flush=True)

    for idx in indices:
        s = f"{idx:03d}"

        # ════════════════════  ERP  ->  Pinhole  ═════════════════════════

        # RGB
        p = scene / "erp_rgb" / f"erp_{s}.png"
        if p.exists():
            img = np.asarray(Image.open(p).convert("RGB"))
            out = _remap(img, m["e2p"], order=1).astype(np.uint8)
            Image.fromarray(out).save(od["erp2pinhole_rgb"] / f"erp2pinhole_{s}.png")
            out_s = _remap(img, m["e2p_s"], order=1).astype(np.uint8)
            Image.fromarray(out_s).save(
                od["erp2pinhole_rgb_256x512"] / f"erp2pinhole_{s}.png")

        # Depth (.npy, float32 – nearest-neighbour)
        p = scene / "erp_depth" / f"erp_depth_{s}.npy"
        if p.exists():
            dep = np.load(p)
            out = _remap(dep, m["e2p"], order=0, fill=0).astype(np.float32)
            np.save(od["erp2pinhole_depth"] / f"erp2pinhole_depth_{s}.npy", out)
            Image.fromarray(_depth_vis(out)).save(
                od["erp2pinhole_depth"] / f"erp2pinhole_depth_{s}.png")
            out_s = _remap(dep, m["e2p_s"], order=0, fill=0).astype(np.float32)
            np.save(od["erp2pinhole_depth_256x512"] / f"erp2pinhole_depth_{s}.npy",
                    out_s)

        # Semantic (.npy, uint32 – nearest-neighbour)
        p = scene / "erp_semantic" / f"erp_semantic_{s}.npy"
        if p.exists():
            sem = np.load(p)
            out = _remap(sem.astype(np.float64), m["e2p"], order=0, fill=0)
            out = out.astype(sem.dtype)
            np.save(od["erp2pinhole_semantic"] / f"erp2pinhole_semantic_{s}.npy", out)
            Image.fromarray(out.astype(np.uint8)).save(
                od["erp2pinhole_semantic"] / f"erp2pinhole_semantic_{s}.png")

        # ════════════════════  Pinhole  ->  ERP  ═════════════════════════

        # RGB
        p = scene / "pinhole_rgb" / f"pinhole_{s}.png"
        if p.exists():
            img = np.asarray(Image.open(p).convert("RGB"))
            out = _remap(img, m["p2e"], order=1, fill=0).astype(np.uint8)
            out[~m["p2e_m"]] = 0
            Image.fromarray(out).save(
                od["pinhole2erp_rgb"] / f"pinhole2erp_{s}.png")
            out_s = _remap(img, m["p2e_s"], order=1, fill=0).astype(np.uint8)
            out_s[~m["p2e_s_m"]] = 0
            Image.fromarray(out_s).save(
                od["pinhole2erp_rgb_256x512"] / f"pinhole2erp_{s}.png")

        # Depth (.npy, float32 – nearest-neighbour; NaN outside FoV)
        p = scene / "pinhole_depth" / f"pinhole_depth_{s}.npy"
        if p.exists():
            dep = np.load(p)
            out = _remap(dep, m["p2e"], order=0, fill=0).astype(np.float32)
            out[~m["p2e_m"]] = np.nan
            np.save(od["pinhole2erp_depth"] / f"pinhole2erp_depth_{s}.npy", out)
            Image.fromarray(_depth_vis(out)).save(
                od["pinhole2erp_depth"] / f"pinhole2erp_depth_{s}.png")
            out_s = _remap(dep, m["p2e_s"], order=0, fill=0).astype(np.float32)
            out_s[~m["p2e_s_m"]] = np.nan
            np.save(od["pinhole2erp_depth_256x512"] / f"pinhole2erp_depth_{s}.npy",
                    out_s)

    elapsed = time.time() - t0
    print(f"[DONE]  {name}  ({elapsed:.1f}s)", flush=True)


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="ERP <-> Pinhole conversion for fair model comparison.")
    ap.add_argument("--dataset-dir",
                    default="/home/rvi-lab/workspace/sound-spaces/dataset",
                    help="Root dataset directory")
    ap.add_argument("--scenes", nargs="*", default=None,
                    help="Scene name(s) to process (default: all)")
    ap.add_argument("--workers", type=int, default=4,
                    help="Parallel workers (0 or 1 = sequential)")
    args = ap.parse_args()

    root = Path(args.dataset_dir)
    if not root.is_dir():
        sys.exit(f"Dataset directory not found: {root}")

    # Resolve scenes
    if args.scenes:
        scenes = [root / s for s in args.scenes]
        missing = [s for s in scenes if not s.is_dir()]
        if missing:
            sys.exit(f"Scene dirs not found: {[s.name for s in missing]}")
    else:
        scenes = sorted(
            d for d in root.iterdir()
            if d.is_dir() and (d / "erp_rgb").is_dir()
        )
    if not scenes:
        sys.exit("No scenes found.")

    print(f"Scenes to process: {len(scenes)}")

    # Build mapping tables (once)
    print("Precomputing mapping tables …", flush=True)
    t0 = time.time()
    maps = build_all_maps()
    print(f"Mapping tables ready ({time.time() - t0:.1f}s)")

    paths = [str(s) for s in scenes]

    if args.workers <= 1:
        _worker_init(maps)
        for p in paths:
            process_scene(p)
    else:
        with mp.Pool(args.workers,
                      initializer=_worker_init,
                      initargs=(maps,)) as pool:
            pool.map(process_scene, paths)

    print("All done.")


if __name__ == "__main__":
    main()
