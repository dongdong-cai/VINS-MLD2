#!/usr/bin/env python3
"""Count the matches that pass abs((lk - nn).mean()) but not abs(lk - nn).mean().

Runs the released tracker (MLD2/visualTracker.py, readImg) on every second image of a EuRoC
bag, without ROS nodes and in the order of the bag, and looks at each match that it accepts:
- a: accepted by both forms of the check, b: accepted by the released form only;
- the distance of the network match from the epipolar line of the ground-truth motion.
A large distance shows a wrong match; a small one does not prove a right one.

Without a GPU, torch.load gets map_location="cpu" here, which the released code lacks.

usage: match_check.py <bag> <ground_truth.csv> [--json file]
"""
import argparse
import functools
import json
import os
import sys

import cv2
import numpy as np
import rosbag
import torch
import yaml
from cv_bridge import CvBridge

REPO = "/opt/catkin_ws/src/VINS_MLD2"
FOCAL = 460.0


def rotation(q):
    """Rotation matrix of the quaternion w, x, y, z."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def epipolar(cams, old, new, pose_old, pose_new):
    """Distance in pixels of new from the epipolar line of old; None without motion."""
    rot = pose_new[0].T @ pose_old[0]
    trans = pose_new[0].T @ (pose_old[1] - pose_new[1])
    if np.linalg.norm(trans) < 0.01:
        return None
    skew = np.array([[0, -trans[2], trans[1]], [trans[2], 0, -trans[0]],
                     [-trans[1], trans[0], 0]])
    ones = np.ones((len(old), 1))
    x_old = np.hstack([cams.liftProjective(old.astype(float)), ones])
    x_new = np.hstack([cams.liftProjective(new.astype(float)), ones])
    line = x_old @ (skew @ rot).T
    return FOCAL * np.abs((line * x_new).sum(1)) / np.linalg.norm(line[:, :2], axis=1)


def main():
    """Run the tracker and print the counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag")
    parser.add_argument("truth")
    parser.add_argument("--json")
    args = parser.parse_args()

    os.chdir(f"{REPO}/MLD2")               # relative path of the weights
    sys.path.insert(0, f"{REPO}/MLD2")
    import visualTracker as vt
    from utils.camera import PinholeCamera
    with open("config/EuRoc.yaml", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    cfg["show_img"] = False
    cams = PinholeCamera(**{k: cfg[k] for k in ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2")})
    store = cv2.FileStorage(f"{REPO}/VINS-Mono/config/euroc/euroc_config.yaml",
                            cv2.FILE_STORAGE_READ)
    r_ic = store.getNode("extrinsicRotation").mat()
    t_ic = store.getNode("extrinsicTranslation").mat().ravel()
    truth = np.loadtxt(args.truth, delimiter=",", usecols=range(8))
    truth[:, 0] *= 1e-9

    def camera_pose(stamp):
        """Ground-truth camera pose, None if there is none within 5 ms."""
        i = int(np.abs(truth[:, 0] - stamp).argmin())
        if abs(truth[i, 0] - stamp) > 0.005:
            return None
        r_wb = rotation(truth[i, 4:8])
        return r_wb @ r_ic, truth[i, 1:4] + r_wb @ t_ic

    # Note what the tracker computes; its own code is not changed.
    seen = {}
    flow, match = cv2.calcOpticalFlowPyrLK, vt.nn_match_two_way

    def flow_noted(img0, img1, pts, *rest, **named):
        seen["old"], result = pts, flow(img0, img1, pts, *rest, **named)
        seen["lk"], seen["st"] = result[0], result[1].ravel() == 1
        return result

    def match_noted(cur, pre, *rest):
        result = match(cur, pre, *rest)
        seen["nn"] = tracker.cur_frame_l["keyPoint"].astype(np.float32)[result[0]]
        return result

    if not torch.cuda.is_available():
        torch.load = functools.partial(torch.load, map_location="cpu")
    tracker = vt.VisualTracker(cfg, cams)
    cv2.calcOpticalFlowPyrLK, vt.nn_match_two_way = flow_noted, match_noted
    bridge, rows, dist = CvBridge(), [], {"a": [], "b": []}
    pose_old, printed = None, sys.stdout
    with rosbag.Bag(args.bag) as bag, open(os.devnull, "w", encoding="utf-8") as null:
        for number, (_, msg, _) in enumerate(bag.read_messages("/cam0/image_raw")):
            if number % 2 == 0:            # as feature_tracker.py
                continue
            img = cv2.convertScaleAbs(bridge.imgmsg_to_cv2(msg, "mono16"), alpha=255 / 65535)
            seen.clear()
            sys.stdout = null
            try:
                tracker.readImg(img)
            finally:
                sys.stdout = printed
            pose_new = camera_pose(msg.header.stamp.to_sec())
            if "lk" in seen:
                diff = seen["lk"] - seen["nn"]
                released, corrected = np.abs(diff.mean(1)), np.abs(diff).mean(1)
                ok = seen["st"]
                first = int((ok & (released < cfg["max_match_error"])).sum())
                wide = len(ok) - first > 30
                limit = 25 if wide else cfg["max_match_error"]
                kept = ok & (released < limit)
                if kept.sum() != tracker.match_nums:
                    raise SystemExit("[match] the count differs from the tracker's own")
                only = kept & (corrected >= limit)
                rows.append((int(kept.sum()), int(only.sum()), int(wide)))
                if pose_old and pose_new and kept.any():
                    away = epipolar(cams, seen["old"], seen["nn"], pose_old, pose_new)
                    if away is not None:
                        dist["a"] += away[kept & ~only].tolist()
                        dist["b"] += away[only].tolist()
            pose_old = pose_new
    rows = np.array(rows)
    out = {"frames": len(rows), "frames_limit_25": int(rows[:, 2].sum()),
           "accepted": int(rows[:, 0].sum()), "released_only": int(rows[:, 1].sum()),
           "released_only_at_limit_25": int(rows[rows[:, 2] == 1, 1].sum()),
           "frames_with_released_only": int((rows[:, 1] > 0).sum())}
    for key, name in (("a", "both"), ("b", "released_only")):
        val = np.array(dist[key])
        out[f"epipolar_{name}"] = {"n": len(val)} if not len(val) else {
            "n": len(val), "median_px": float(np.median(val)),
            "share_above_3px": float((val > 3).mean())}
    print("[match]", json.dumps(out, indent=1))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as stream:
            json.dump({**out, "per_frame": rows.tolist()}, stream)


if __name__ == "__main__":
    main()
