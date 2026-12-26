#!/usr/bin/env python3
"""HPatches evaluation of the released MLD2 weights (section 5 of the readme).

The readme combines R2D2's extract.py (--top-k 2000) with ASLFeat's hseq_eval.py and leaves
the adaptation to the user. This script does both steps:
- extraction: the multi-scale procedure of R2D2 with its default parameters. MLD2 has no
  reliability output, so only the repeatability is used as threshold and score, and each
  image is resized to multiples of 4 pixels, which the network needs;
- evaluation: the protocol of hseq_eval.py with ASLFeat's own Evaluator class. Only its
  TensorFlow nearest-neighbour graph is replaced, by the same mutual check in PyTorch.

usage: hpatches_eval.py <hpatches-sequences-release> [--json file]
"""
import argparse
import json
import pathlib
import sys
import types

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MLD2_DIR = "/opt/catkin_ws/src/VINS_MLD2/MLD2"
IGNORED = {"v_artisans", "v_astronautis", "v_talent", "i_contruction", "i_crownnight",
           "i_dc", "i_pencils", "i_whitebuilding"}   # ASLFeat/configs/hseq_eval.yaml
NAMES = ("n_feat", "rep", "precision", "matching_score", "recall", "MMA",
         "homography_accuracy")
README = (2000, 0.6137987, 0.77793497, 0.29641402, 0.45165068, 0.76863936, 0.7114814)
TOLERANCE = 0.03
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

sys.path[:0] = [MLD2_DIR, "/opt/aslfeat"]
sys.modules.setdefault("tensorflow", types.ModuleType("tensorflow"))
from evaluator import Evaluator  # noqa: E402
from nets.mld2 import MLD2_Net, norm_RGB  # noqa: E402


class TorchEvaluator(Evaluator):
    """ASLFeat's evaluator with the matcher in PyTorch."""

    def bf_matcher_graph(self):
        """No TensorFlow graph is needed."""

    def mnn_matcher(self, sess, descriptors_a, descriptors_b):
        """Return the mutual nearest neighbours as (n, 2) indices."""
        sim = torch.from_numpy(descriptors_a).to(DEVICE) @ \
            torch.from_numpy(descriptors_b).to(DEVICE).t()
        nn12, nn21 = sim.argmax(1), sim.argmax(0)
        ids = torch.arange(len(nn12), device=DEVICE)
        keep = nn21[nn12] == ids
        return torch.stack([ids[keep], nn12[keep]], 1).cpu().numpy()


def load_net(path):
    """Load the released weights into the authors' network."""
    net = MLD2_Net()
    state = torch.load(path, map_location="cpu")["state_dict"]
    net.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
    return net.eval().to(DEVICE)


@torch.no_grad()
def extract(net, path, top_k=2000, scale_f=2 ** 0.25, min_size=256, max_size=1024, thr=0.7):
    """Multi-scale key points and descriptors, as in R2D2's extract_multiscale."""
    img = norm_RGB(Image.open(path).convert("RGB"))[None].to(DEVICE)
    height, width = img.shape[2:]
    points, scores, descs, scale = [], [], [], 1.0
    while scale + 0.001 >= min_size / max(height, width):
        if scale - 0.001 <= min(1, max_size / max(height, width)):
            # The network needs sides that are multiples of 4 (as in visualTracker.py).
            rows, cols = (size // 4 * 4 for size in img.shape[2:])
            res = net(imgs=[F.interpolate(img, (rows, cols), mode="bilinear",
                                          align_corners=False)])
            rep, desc = res["repeatability"][0], res["descriptors"][0]
            peak = (rep == F.max_pool2d(rep, 3, 1, 1)) & (rep >= thr)
            y, x = peak.nonzero().t()[2:4]
            points.append(torch.stack([x * width / cols, y * height / rows], 1))
            scores.append(rep[0, 0, y, x])
            descs.append(desc[0, :, y, x].t())
        scale /= scale_f
        img = F.interpolate(img, (round(height * scale), round(width * scale)),
                            mode="bilinear", align_corners=False)
    best = torch.cat(scores).argsort()[-top_k:]
    return (torch.cat(points)[best].double().cpu().numpy(),
            torch.cat(descs)[best].float().cpu().numpy(), (height, width))


def pair_stats(ev, ref, test, homo):
    """Statistics of one image pair, following matcher() in ASLFeat's hseq_eval.py."""
    (pts0, desc0, shape0), (pts1, desc1, shape1) = ref, test
    matches = ev.feature_matcher(None, desc0, desc1)
    mma = len(ev.get_inlier_matches(pts0, pts1, matches, homo)) / max(len(matches), 1)
    mask0, mask1 = ev.get_covisible_mask(pts0, pts1, shape0, shape1, homo)
    cov0, cov1 = pts0[mask0], pts1[mask1]
    n_cov = max((len(cov0) + len(cov1)) / 2, 1)
    n_gt = ev.get_gt_matches(cov0, cov1, homo)
    matches = ev.feature_matcher(None, desc0[mask0], desc1[mask1])
    correct = ev.compute_homography_accuracy(cov0, cov1, shape0, matches, homo)
    good = len(ev.get_inlier_matches(cov0, cov1, matches, homo))
    return np.array([min(len(pts0), len(pts1)), n_gt / n_cov, good / max(len(matches), 1),
                     good / n_cov, good / max(n_gt, 1), mma, correct])


def main():
    """Evaluate all sequences and compare with the numbers of the readme."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=pathlib.Path)
    parser.add_argument("--json", type=pathlib.Path)
    args = parser.parse_args()
    cv2.setRNGSeed(0)
    net = load_net(f"{MLD2_DIR}/weights/mld2_v1.pt")
    evaluator = TorchEvaluator({"err_thld": 3})
    seqs = sorted(p for p in args.root.iterdir()
                  if p.is_dir() and p.name[:2] in ("v_", "i_") and p.name not in IGNORED)
    stats = {}
    for number, seq in enumerate(seqs, 1):
        feats = [extract(net, seq / f"{i}.ppm") for i in range(1, 7)]
        stats[seq.name] = np.mean([
            pair_stats(evaluator, feats[0], feats[i - 1], np.loadtxt(seq / f"H_1_{i}"))
            for i in range(2, 7)], axis=0)
        if number % 12 == 0:
            print(f"[hpatches] {number}/{len(seqs)} sequences", flush=True)
    mean = {key: np.mean([v for k, v in stats.items() if k[0] in kinds], axis=0)
            for key, kinds in (("i", "i"), ("v", "v"), ("all", "iv"))}
    print(f"[hpatches] {len(seqs)} sequences on {DEVICE}")
    print(f"{'metric':22s}{'light':>11s}{'viewpoint':>11s}{'all':>11s}{'readme':>11s}{'diff':>11s}")
    good = len(seqs) == 108
    for k, name in enumerate(NAMES):
        diff = mean["all"][k] - README[k]
        good = good and abs(diff) <= TOLERANCE
        print(f"{name:22s}{mean['i'][k]:11.4f}{mean['v'][k]:11.4f}{mean['all'][k]:11.4f}"
              f"{README[k]:11.4f}{diff:+11.4f}")
    print(f"[hpatches] {'PASS' if good else 'FAIL'} (each within {TOLERANCE} of the readme)")
    if args.json:
        args.json.write_text(json.dumps({k: v.tolist() for k, v in mean.items()}))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
