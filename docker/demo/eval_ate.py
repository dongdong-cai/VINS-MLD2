#!/usr/bin/env python3
"""Position error of one EuRoC run and check that no image was dropped.

usage: eval_ate.py <run_dir> <ground_truth.csv> <images_in_bag>
Prints one line and writes result.json in run_dir. Exit code 0 = all conditions met.
"""
import json
import pathlib
import re
import sys

import numpy as np

LIMIT = 0.5          # m, ATE RMSE of the VIO output
MIN_COVER = 0.90


def align(est, ref, with_scale=False):
    """Least-squares similarity (Umeyama); return the residual norms and the scale."""
    mu_e, mu_r = est.mean(0), ref.mean(0)
    u, d, vt = np.linalg.svd((ref - mu_r).T @ (est - mu_e) / len(est))
    fix = np.diag([1, 1, np.sign(np.linalg.det(u) * np.linalg.det(vt))])
    rot = u @ fix @ vt
    scale = np.trace(np.diag(d) @ fix) / ((est - mu_e) ** 2).sum(1).mean() if with_scale else 1.0
    return np.linalg.norm(ref - mu_r - scale * (est - mu_e) @ rot.T, axis=1), scale


def ate(path, truth):
    """RMSE (rigid), RMSE (with scale), scale, used poses and their times."""
    est = np.loadtxt(path, ndmin=2) if path.exists() and path.stat().st_size else np.zeros((0, 8))
    if len(est) < 10:
        return None
    pos = np.clip(np.searchsorted(truth[:, 0], est[:, 0]), 1, len(truth) - 1)
    pos -= (est[:, 0] - truth[pos - 1, 0]) < (truth[pos, 0] - est[:, 0])
    near = np.abs(truth[pos, 0] - est[:, 0]) < 0.01
    est, ref = est[near], truth[pos[near]]
    if len(est) < 10:
        return None
    rigid, _ = align(est[:, 1:4], ref[:, 1:4])
    similar, scale = align(est[:, 1:4], ref[:, 1:4], True)
    return {"rmse": float(np.sqrt((rigid ** 2).mean())), "max": float(rigid.max()),
            "rmse_scaled": float(np.sqrt((similar ** 2).mean())), "scale": float(scale),
            "poses": len(est)}, est[:, 0]


def main():
    """Evaluate one run."""
    run, images = pathlib.Path(sys.argv[1]), int(sys.argv[3])
    truth = np.loadtxt(sys.argv[2], delimiter=",", usecols=(0, 1, 2, 3))
    truth[:, 0] *= 1e-9
    result = {"images": images}
    tracker = (run / "tracker.log").read_text(errors="replace")
    # The MLD2 tracker uses every second image and prints a counter for each one it handles.
    counts = [int(v) for v in re.findall(r"Current frame is (\d+)", tracker)]
    result["tracked"] = counts[-1] if counts else None
    infer = [float(v) for v in re.findall(r"model inference ([\d.]+) ms", tracker)]
    total = [float(v) for v in re.findall(r"takes a total of ([\d.]+) ms", tracker)]
    if total:
        result["ms_inference"], result["ms_total"] = np.median(infer), np.median(total)
        result["ms_total_p99"] = np.percentile(total, 99)
    nodes = (run / "estimator.log").read_text(errors="replace")
    result["restarts"] = len(re.findall(r"system reboot!", nodes))
    vio = ate(run / "vins_result_no_loop.txt", truth)
    good = vio is not None and result["restarts"] == 0
    if counts:
        good = good and result["tracked"] == images // 2
    if vio:
        result["vio"], times = vio
        gaps = np.diff(times)
        result["cover"] = float(gaps[gaps < 0.16].sum() / (truth[-1, 0] - times[0]))
        result["start_s"] = float(times[0] - truth[0, 0])
        good = good and result["cover"] >= MIN_COVER and result["vio"]["rmse"] <= LIMIT
    loop = ate(run / "vins_result_loop.txt", truth)
    if loop:
        result["loop"] = loop[0]
    result["ok"] = bool(good)
    (run / "result.json").write_text(json.dumps(result, indent=1))
    rmse = [f"{result[k]['rmse']:.3f}" if k in result else "-" for k in ("vio", "loop")]
    print(f"[euroc] {run.name}: ATE RMSE vio {rmse[0]} m, loop {rmse[1]} m, "
          f"scale {result.get('vio', {}).get('scale', 0):.4f}, cover {result.get('cover', 0):.3f}, "
          f"images {images}, tracked {result['tracked']}, restarts {result['restarts']}, "
          f"tracker {result.get('ms_total', 0):.0f} ms (network {result.get('ms_inference', 0):.0f}) "
          f"-> {'ok' if good else 'NOT ok'}")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
