#!/usr/bin/env python3
"""Resume-capable ERP <-> Pinhole conversion.

Wraps the same logic as convert_erp_pinhole.py but:
  - Skips images that already have output files (resume after crash/OOM)
  - Processes one scene at a time sequentially to minimise peak memory
  - Explicitly frees memory (gc.collect) between scenes

Usage:
    # Resume all remaining scenes
    python scripts/convert_erp_pinhole_resume.py

    # Specific scenes only
    python scripts/convert_erp_pinhole_resume.py --scenes b8cTxDM8gDG e9zR4mvMWw7
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

# ── Fixed camera parameters (same as original) ──────────────────────────────
ERP_W, ERP_H = 1024, 512
PIN_W, PIN_H = 1280, 720
HFOV_DEG = 90.0
MODEL_H, MODEL_W = 256, 512

FX = float(PIN_W / (2.0 * np.tan(np.radians(HFOV_DEG / 2.0))))
FX = round(FX, 10)
FY = FX
CX = PIN_W / 2.0
CY = PIN_H / 2.0


# ── Intrinsics helpers ──────────────────────────────────────────────────────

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


# ── Mapping-table builders ──────────────────────────────────────────────────

def _build_erp2pin(out_w, out_h, fx, fy, cx, cy):
    u_p, v_p = np.meshgrid(
        np.arange(out_w, dtype=np.float64),
        np.arange(out_h, dtype=np.float64),
    )
    dx = (u_p - cx) / fx
    dy = -(v_p - cy) / fy
    dz = -np.ones_like(dx)
    norm = np.sqrt(dx * dx + dy * dy + dz * dz)
    dx /= norm; dy /= norm; dz /= norm
    theta = np.arccos(np.clip(-dy, -1.0, 1.0))
    phi = np.arctan2(-dx, dz) % (2.0 * np.pi)
    u_erp = phi * ERP_W / (2.0 * np.pi)
    v_erp = (ERP_H - 1) - theta * ERP_H / np.pi
    return np.array([v_erp, u_erp])


def _build_pin2erp(erp_w, erp_h, fx, fy, cx, cy):
    u_e, v_e = np.meshgrid(
        np.arange(erp_w, dtype=np.float64),
        np.arange(erp_h, dtype=np.float64),
    )
    phi = u_e * 2.0 * np.pi / erp_w
    theta = (erp_h - 1 - v_e) * np.pi / erp_h
    dx = -np.sin(phi) * np.sin(theta)
    dy = -np.cos(theta)
    dz = np.cos(phi) * np.sin(theta)
    valid = dz < 0
    neg_dz = np.where(valid, -dz, 1.0)
    u_pin = fx * dx / neg_dz + cx
    v_pin = cy - fy * dy / neg_dz
    valid &= ((u_pin >= 0) & (u_pin <= PIN_W - 1) &
              (v_pin >= 0) & (v_pin <= PIN_H - 1))
    return np.array([v_pin, u_pin]), valid


def build_all_maps():
    maps = {}
    maps["e2p"] = _build_erp2pin(PIN_W, PIN_H, FX, FY, CX, CY)
    sx = MODEL_W / PIN_W
    sy = MODEL_H / PIN_H
    maps["e2p_s"] = _build_erp2pin(MODEL_W, MODEL_H, FX * sx, FY * sy, CX * sx, CY * sy)
    maps["p2e"], maps["p2e_m"] = _build_pin2erp(ERP_W, ERP_H, FX, FY, CX, CY)
    maps["p2e_s"], maps["p2e_s_m"] = _build_pin2erp(MODEL_W, MODEL_H, FX, FY, CX, CY)
    return maps


# ── Remapping utility ───────────────────────────────────────────────────────

def _remap(img, coords, order=1, fill=0):
    if img.ndim == 3:
        return np.stack([
            map_coordinates(img[:, :, c], coords, order=order, mode="constant", cval=fill)
            for c in range(img.shape[2])
        ], axis=-1)
    return map_coordinates(img, coords, order=order, mode="constant", cval=fill)


def _depth_vis(depth, max_depth=10.0):
    d = depth.copy()
    invalid = np.isnan(d) | (d <= 0)
    d = np.clip(d / max_depth, 0.0, 1.0) * 255.0
    d[invalid] = 0
    return d.astype(np.uint8)


# ── Per-scene processing (resume-capable) ───────────────────────────────────

def process_scene(scene: Path, maps: dict) -> None:
    name = scene.name

    # Save camera intrinsics
    intrinsics = {"pinhole": _pinhole_intrinsics_dict(), "erp": _erp_intrinsics_dict()}
    (scene / "camera_intrinsics.json").write_text(json.dumps(intrinsics, indent=2) + "\n")

    # Discover image indices
    erp_rgb_dir = scene / "erp_rgb"
    if not erp_rgb_dir.is_dir():
        print(f"[SKIP] {name}: no erp_rgb/")
        return
    indices = sorted(int(p.stem.split("_")[1]) for p in erp_rgb_dir.glob("erp_*.png"))
    if not indices:
        print(f"[SKIP] {name}: empty erp_rgb/")
        return

    # Create output directories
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
    total = len(indices)
    skipped = 0
    processed = 0

    print(f"[START] {name}  ({total} images)", flush=True)

    m = maps
    for idx in indices:
        s = f"{idx:03d}"

        # ════════════════════  ERP -> Pinhole  ═══════════════════════════

        # RGB
        p = scene / "erp_rgb" / f"erp_{s}.png"
        out_path = od["erp2pinhole_rgb"] / f"erp2pinhole_{s}.png"
        out_path_s = od["erp2pinhole_rgb_256x512"] / f"erp2pinhole_{s}.png"
        if p.exists() and not (out_path.exists() and out_path_s.exists()):
            img = np.asarray(Image.open(p).convert("RGB"))
            if not out_path.exists():
                out = _remap(img, m["e2p"], order=1).astype(np.uint8)
                Image.fromarray(out).save(out_path)
                del out
            if not out_path_s.exists():
                out_s = _remap(img, m["e2p_s"], order=1).astype(np.uint8)
                Image.fromarray(out_s).save(out_path_s)
                del out_s
            del img

        # Depth
        p = scene / "erp_depth" / f"erp_depth_{s}.npy"
        out_npy = od["erp2pinhole_depth"] / f"erp2pinhole_depth_{s}.npy"
        out_png = od["erp2pinhole_depth"] / f"erp2pinhole_depth_{s}.png"
        out_npy_s = od["erp2pinhole_depth_256x512"] / f"erp2pinhole_depth_{s}.npy"
        if p.exists() and not (out_npy.exists() and out_png.exists() and out_npy_s.exists()):
            dep = np.load(p)
            if not (out_npy.exists() and out_png.exists()):
                out = _remap(dep, m["e2p"], order=0, fill=0).astype(np.float32)
                np.save(out_npy, out)
                Image.fromarray(_depth_vis(out)).save(out_png)
                del out
            if not out_npy_s.exists():
                out_s = _remap(dep, m["e2p_s"], order=0, fill=0).astype(np.float32)
                np.save(out_npy_s, out_s)
                del out_s
            del dep

        # Semantic
        p = scene / "erp_semantic" / f"erp_semantic_{s}.npy"
        out_npy_sem = od["erp2pinhole_semantic"] / f"erp2pinhole_semantic_{s}.npy"
        out_png_sem = od["erp2pinhole_semantic"] / f"erp2pinhole_semantic_{s}.png"
        if p.exists() and not (out_npy_sem.exists() and out_png_sem.exists()):
            sem = np.load(p)
            out = _remap(sem.astype(np.float64), m["e2p"], order=0, fill=0)
            out = out.astype(sem.dtype)
            np.save(out_npy_sem, out)
            Image.fromarray(out.astype(np.uint8)).save(out_png_sem)
            del sem, out

        # ════════════════════  Pinhole -> ERP  ═══════════════════════════

        # RGB
        p = scene / "pinhole_rgb" / f"pinhole_{s}.png"
        out_path = od["pinhole2erp_rgb"] / f"pinhole2erp_{s}.png"
        out_path_s = od["pinhole2erp_rgb_256x512"] / f"pinhole2erp_{s}.png"
        if p.exists() and not (out_path.exists() and out_path_s.exists()):
            img = np.asarray(Image.open(p).convert("RGB"))
            if not out_path.exists():
                out = _remap(img, m["p2e"], order=1, fill=0).astype(np.uint8)
                out[~m["p2e_m"]] = 0
                Image.fromarray(out).save(out_path)
                del out
            if not out_path_s.exists():
                out_s = _remap(img, m["p2e_s"], order=1, fill=0).astype(np.uint8)
                out_s[~m["p2e_s_m"]] = 0
                Image.fromarray(out_s).save(out_path_s)
                del out_s
            del img

        # Depth
        p = scene / "pinhole_depth" / f"pinhole_depth_{s}.npy"
        out_npy = od["pinhole2erp_depth"] / f"pinhole2erp_depth_{s}.npy"
        out_png = od["pinhole2erp_depth"] / f"pinhole2erp_depth_{s}.png"
        out_npy_s = od["pinhole2erp_depth_256x512"] / f"pinhole2erp_depth_{s}.npy"
        if p.exists() and not (out_npy.exists() and out_png.exists() and out_npy_s.exists()):
            dep = np.load(p)
            if not (out_npy.exists() and out_png.exists()):
                out = _remap(dep, m["p2e"], order=0, fill=0).astype(np.float32)
                out[~m["p2e_m"]] = np.nan
                np.save(out_npy, out)
                Image.fromarray(_depth_vis(out)).save(out_png)
                del out
            if not out_npy_s.exists():
                out_s = _remap(dep, m["p2e_s"], order=0, fill=0).astype(np.float32)
                out_s[~m["p2e_s_m"]] = np.nan
                np.save(out_npy_s, out_s)
                del out_s
            del dep

        processed += 1
        if processed % 50 == 0:
            print(f"  {name}: {processed}/{total} done ...", flush=True)

    elapsed = time.time() - t0
    print(f"[DONE]  {name}  ({processed} images, {elapsed:.1f}s)", flush=True)

    # Free scene data from memory
    gc.collect()


# ── CLI ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Resume-capable ERP <-> Pinhole conversion.")
    ap.add_argument("--dataset-dir",
                    default="/home/rvi-lab/workspace/sound-spaces/dataset",
                    help="Root dataset directory")
    ap.add_argument("--scenes", nargs="*", default=None,
                    help="Scene name(s) to process (default: all incomplete)")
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
        # Auto-detect: scenes with erp_rgb that need conversion work
        scenes = []
        for d in sorted(root.iterdir()):
            if not d.is_dir() or not (d / "erp_rgb").is_dir():
                continue
            erp_count = len(list((d / "erp_rgb").glob("erp_*.png")))
            if erp_count == 0:
                continue
            # Check if conversion is complete
            e2p_dir = d / "erp2pinhole_rgb"
            if not e2p_dir.is_dir():
                scenes.append(d)
                continue
            conv_count = len(list(e2p_dir.glob("erp2pinhole_*.png")))
            if conv_count < erp_count:
                scenes.append(d)

    if not scenes:
        print("All scenes are already fully converted!")
        return

    print(f"Scenes to process: {len(scenes)}")
    for s in scenes:
        erp_count = len(list((s / "erp_rgb").glob("erp_*.png")))
        e2p_dir = s / "erp2pinhole_rgb"
        conv_count = len(list(e2p_dir.glob("erp2pinhole_*.png"))) if e2p_dir.is_dir() else 0
        print(f"  {s.name}: {conv_count}/{erp_count} already done")

    # Build mapping tables once
    print("\nPrecomputing mapping tables ...", flush=True)
    t0 = time.time()
    maps = build_all_maps()
    print(f"Mapping tables ready ({time.time() - t0:.1f}s)\n")

    # Process scenes sequentially (memory-safe)
    total_t0 = time.time()
    for i, scene in enumerate(scenes, 1):
        print(f"\n--- Scene {i}/{len(scenes)} ---")
        process_scene(scene, maps)

    print(f"\n{'='*60}")
    print(f"All done! ({len(scenes)} scenes, {time.time() - total_t0:.1f}s total)")


if __name__ == "__main__":
    main()
