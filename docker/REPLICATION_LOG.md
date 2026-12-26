---
venue: IROS
year: 2025
repo: dongdong-cai__VINS-MLD2
url: https://github.com/dongdong-cai/VINS-MLD2
commit: 10a5e73
paper: "VINS-MLD2: Monocular Visual-Inertial SLAM With Multi-level Detector and Descriptor"
languages: C++, Python
ros: ROS 1 Noetic
upstream_docker: "VINS-Mono/docker/Dockerfile only (the original VINS-Mono file, Kinetic, no PyTorch; not tried)"
replication_files: docker/Dockerfile.demo, docker/fetch_data.py, docker/demo/run_demo.sh, docker/demo/run_euroc.sh, docker/demo/eval_ate.py, docker/demo/hpatches_eval.py, docker/demo/match_check.py, docker/suggested_fix.patch
base_image: ros:noetic-ros-base-focal
gpu_required: "yes"
data: "downloaded EuRoC MH_01_easy, MH_05_difficult, V1_03_difficult, V2_02_medium (complete bags, 5.3 GB compressed) and HPatches sequences (1.3 GB)"
demo: "released MLD2 weights on HPatches against the numbers of the readme; full SLAM system on four EuRoC sequences with ATE and dropped-image check; original VINS-Mono tracker as baseline"
run_command: "docker build -t osrr/dongdong-cai__vins-mld2:demo -f docker/Dockerfile.demo . && docker run --rm --gpus all --user $(id -u):$(id -g) -v <data>:/data:ro -v <out>:/out osrr/dongdong-cai__vins-mld2:demo"
result: partial
result_detail: "Criterion FAIL. HPatches with the released weights: MMA 0.742 (readme 0.769), repeatability 0.595 (0.614), homography accuracy 0.656 (0.711, limit 0.03 missed). EuRoC ATE, 2 planned runs, no image dropped: MH_01 0.221/0.225, MH_05 0.241/0.252, V2_02 0.129/0.142 m; V1_03_difficult fails (restart after a wrong initialisation in 1 of 2 runs, 0.474 m in the other; 3 of 3 extra runs above 0.5 m). The paper's EuRoC table is closed access and was not compared"
fixes: "OpenCV 4 names (CV_*) by a force-included header; numpy 1.23.5 for np.float; distribution CMake instead of the CMake 4 that pip brings; output paths and show_img changed in copies of the configs; dead EuRoC server replaced"
image_size: 8.7 GB
build_minutes: 37
work_minutes: 393
date: "2026-12-25"
---

## Summary

VINS-MLD2 replaces the optical-flow front end of VINS-Mono by a network (MLD2: key points and descriptors) whose matches are fused with
Lucas-Kanade tracks. The code builds and runs on ROS Noetic with the released weights, without changes to the sources.

The result is **partial** and the criterion fails in both parts. On HPatches the released weights give numbers close to those of the readme, but the
homography accuracy is 0.056 lower (limit 0.03). On EuRoC the system tracks MH_01_easy, MH_05_difficult and V2_02_medium with errors similar to those of the original
VINS-Mono tracker (a little lower on MH_05). On V1_03_difficult it usually starts with a wrong scale: only 1 of 5 runs without dropped images stays below 0.5 m,
while the original tracker gives 0.147 m in both runs.

The paper is closed access (IEEE) and no open copy was found, so **its EuRoC table could not be read and the EuRoC errors below are not
compared with the paper**. The only numbers of the authors used here are the HPatches ones printed in `readme.md`.

## Repository

- `MLD2/feature_tracker.py`: ROS node. It processes every second image (20 Hz to 10 Hz) and publishes `/feature_tracker/feature`.
- `MLD2/visualTracker.py`: `readImg` (network on every frame) and `readImgAdaptive` (network only when needed, `adaptive_call`).
- `MLD2/weights/mld2_v1.pt`: released weights. No training code.
- `VINS-Mono/`: estimator, pose graph, camera models. The original `feature_tracker` package is missing, so the baseline fetches it from
  HKUST-Aerial-Robotics/VINS-Mono at commit 90dabb5.
- EuRoC ground truth for all sequences is in `VINS-Mono/benchmark_publisher/config`.

## Steps

1. **Criterion, written before the first run:**
   A. HPatches: each average within 0.03 of the readme. B. EuRoC, four sequences chosen beforehand, two runs each: every second image
   processed, no estimator restart, at least 90 % of the time covered after initialisation, ATE RMSE of the VIO output at most 0.5 m (rigid
   alignment, no scale). PASS = A and B. The baseline is reported but is not a condition.
2. **Data.** The old ASL server did not answer and the ETH Research Collection gave about 25 kB/s per connection. `docker/fetch_data.py`
   takes the bytes of the chosen bags from a Hugging Face mirror of the same zip files. The CRC-32 of each inflated bag equals the one in the index of
   the ETH originals.
3. **Build.** Three fixes: CMake 4, installed by pip as a dependency of PyTorch, rejects `cmake_minimum_required(2.8.3)`, so `/usr/bin/cmake`
   is used; the `CV_*` names of OpenCV 3 come from a small force-included header; `numpy==1.23.5` because `utils/tools.py` uses `np.float`.
4. **HPatches.** The readme says to put MLD2 into R2D2's `extract.py` and to feed the result to ASLFeat's `hseq_eval.py`, without giving the changes.
   `hpatches_eval.py` does this with R2D2's default parameters and ASLFeat's own `Evaluator` class (its TensorFlow matcher is replaced by the same mutual
   nearest neighbour in PyTorch). Two choices are ours: MLD2 has no reliability output, so the score is the repeatability alone; and the network
   crashes when the image sides are not multiples of 4, so each scale is resized to multiples of 4, as the authors' tracker does. The crash
   was found in a test with two sequences, before the full evaluation.
5. **EuRoC.** The authors' `euroc.launch`, `euroc_config.yaml` and `EuRoc.yaml`, with only the output paths and `show_img` changed (it needs a display).
   The first MLD2 run at real-time speed dropped 14 of 1074 images (the tracker needed 97 ms per image on a Quadro P3000 with 2 CPUs), so all
   planned MLD2 runs play the bag at half speed.

## Result

### HPatches (108 sequences, 2000 points, 3 px)

| Metric | Readme | Planned run | Difference | Diagnostic: crop instead of resize | Diagnostic: no 1024 px limit |
| --- | --- | --- | --- | --- | --- |
| repeatability | 0.6138 | 0.5950 | -0.019 | 0.5929 | 0.6018 |
| precision | 0.7779 | 0.7559 | -0.022 | 0.7557 | 0.7788 |
| matching score | 0.2964 | 0.3030 | +0.007 | 0.2997 | 0.3092 |
| recall | 0.4517 | 0.4587 | +0.007 | 0.4548 | 0.4654 |
| MMA | 0.7686 | 0.7417 | -0.027 | 0.7415 | 0.7633 |
| homography accuracy | 0.7115 | **0.6556** | **-0.056** | 0.6907 | 0.6907 |

Part A is a **FAIL** by the criterion: six of the seven averages (the number of points included) are within 0.03, the homography accuracy is not. The two diagnostics were run
afterwards and do not change this. They show that the result depends on details that the readme leaves open: with either one, all
averages are within 0.03. Without R2D2's limit of 1024 pixels (`--max-size`) MMA and precision come within 0.006 of the readme. Did the authors use that? Not confirmed.
A repeatability threshold of 0.8 instead of 0.7 changes nothing.

### EuRoC (position ATE RMSE in m, VIO / with loop closure)

| Sequence | MLD2, planned run 1 | MLD2, planned run 2 | Original VINS-Mono tracker, 2 runs | Extra: adaptive matching, 1 run |
| --- | --- | --- | --- | --- |
| MH_01_easy | 0.221 / 0.088 | 0.225 / 0.068 | 0.209 / 0.057, 0.209 / 0.059 | 0.205 / 0.074 |
| MH_05_difficult | 0.241 / 0.197 | 0.252 / 0.200 | 0.295 / 0.158, 0.327 / 0.138 | 0.256 / 0.229 |
| V2_02_medium | 0.129 / 0.110 | 0.142 / 0.107 | 0.135 / 0.089, 0.106 / 0.094 | 0.129 / 0.105 |
| V1_03_difficult | **16.5 / 16.6, 1 restart** | 0.474 / 0.358 | 0.147 / 0.196, 0.147 / 0.134 | 144.8 / 143.3, 1 restart |

Part B is a **FAIL** because of V1_03_difficult; the six planned runs on the other sequences pass. In every run of the table the tracker processed all
its images (1841, 1136, 1174 and 1074).

- **V1_03_difficult, three more runs** (same settings, after the planned ones): 0.754 m without restart, 238 m with 1 restart, 132 m with 2 restarts.
- **What happens there.** The estimator initialises about 7 s after the start with a wrong scale. The position then diverges until the estimator's failure
  detection restarts it, and the restart begins a new coordinate frame, so the error over the whole run means little. After the last restart the error
  is low in most runs: 0.45 m (planned run 1), 0.070 and 0.078 m (extra runs), 0.080 m (adaptive, only the last 18 s). So the tracks are good enough once the start is right.
  Matching is hard here: 75 of 1073 frames have fewer than 30 matches after the fusion (2 on MH_05 and V2_02), and the median is 101 matches against 121 to 139 on the others.
  Would the authors' computer or settings start correctly? Not confirmed.
- **Real-time speed.** The first run on V1_03_difficult dropped 14 images and also restarted (34.6 m). It is not counted as a result of the method.
- **Adaptive matching** (`adaptive_call: true`, off in the authors' EuRoC file) gives similar errors and also fails on V1_03_difficult.
- In `result.json` of the runs before 14:50 the field `restarts` counts two log lines per restart (2 means one restart); this was corrected in `eval_ate.py`.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/dongdong-cai__VINS-MLD2.git
cd dongdong-cai__VINS-MLD2
docker build --progress=plain -t osrr/dongdong-cai__vins-mld2:demo -f docker/Dockerfile.demo .
python3 docker/fetch_data.py <data>
python3 docker/fetch_data.py <data> hpatches
mkdir -p <out>
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v <data>:/data:ro -v <out>:/out \
  osrr/dongdong-cai__vins-mld2:demo run_demo.sh hpatches                          # 3 minutes
docker run --rm --gpus all --user "$(id -u):$(id -g)" -e RUNS=2 -e TRACKERS=mld2 -v <data>:/data:ro -v <out>:/out \
  osrr/dongdong-cai__vins-mld2:demo run_demo.sh euroc                              # 40 minutes at half speed
```

`-e TRACKERS=vins -e RATE=1` runs the baseline, `-e ADAPTIVE=true` the adaptive matching. The runs above also used `--cpus=2 --memory=6g`.

## Limitations / notes

- No comparison with the paper's EuRoC table (closed access). Not run: the other seven EuRoC sequences, TUM VI, VIODE, the D435i camera, other networks.
- **No CPU path for the tracker as released:** `utils/tools.py:38` calls `torch.load` without `map_location`, so it stops without CUDA although the code
  selects "cpu" when there is no GPU. `hpatches_eval.py` also runs on the CPU.
- `work_minutes` is elapsed time; most of it was waiting for the shared GPU (and about 45 minutes for downloads).
- No speed claim: the computer was shared, the container had 2 CPUs, and the GPU is a Quadro P3000 (2017). The tracker needed about 50 to 90 ms
  for the network and 60 to 195 ms in all per image.
- The baseline ran at real-time speed and the network at half speed. The baseline had no gap longer than 0.16 s in its output.
- IMU messages were not counted one by one; the queues (1000 in `rosbag play`, 2000 in the estimator) hold more than 5 s of data.
- The estimator limits its solver by wall-clock time (`max_solver_time: 0.04`), so results can vary with the load and between runs.

## Reviewer note (2026-12-25)

- HPatches was run again: the same averages (MMA 0.7417, homography accuracy 0.6556) and the same FAIL. Separate ATE code gives the errors of all 23
  EuRoC runs to three decimals.
- **Match check in the code** (`MLD2/visualTracker.py:119,134,290,307`): a network match is accepted when `abs((kpt2_lk - kpt2_nn).mean())` is below the
  limit. This is the mean of the signed x and y differences, so an error of +20 px in x and -20 px in y counts as 0 and passes;
  `abs(kpt2_lk - kpt2_nn).mean()` was probably meant. If more than 30 matches are rejected, the limit also rises to 25 px (321 of 1073 frames in one
  V1_03_difficult run). Whether this causes the bad starts on V1_03_difficult is **not known**: a test with the corrected line did not start,
  because of a mistake in the container's network setting, and was not repeated.

## Test of this branch (2026-12-26)

Made after the replication, on a second computer (shared; NVIDIA RTX 3090, container with 3 CPU cores and 24 GB, GPU used by others during some runs,
host load average 0.9 to 22). The image was built again from the Dockerfile. The result of the replication (FAIL) and its limits were not changed.

**V1_03_difficult works here, with the released code.** The failed starts of the first computer (4 of 5 runs without dropped images) did not come back:

| V1_03_difficult, all runs, no image dropped | Good runs (no restart, ATE at most 0.5 m) | VIO ATE RMSE of each run (m) | With loop closure (m) |
| --- | --- | --- | --- |
| released code, real-time speed | 10 of 10 | 0.093 0.120 0.103 0.116 0.106 0.120 0.093 0.092 0.213 0.122 | 0.091 0.131 0.101 0.111 0.099 0.119 0.087 0.099 0.183 0.118 |
| released code, half speed | 5 of 5 | 0.092 0.093 0.093 0.093 0.092 | 0.101 0.089 0.100 0.097 0.099 |
| corrected match check, real-time speed | 10 of 10 | 0.095 0.097 0.095 0.097 0.100 0.099 0.092 0.098 0.099 0.093 | 0.350 0.386 0.359 0.375 0.360 0.080 0.356 0.377 0.080 0.354 |
| corrected match check, half speed | 5 of 5 | 0.096 0.097 0.097 0.096 0.096 | 0.384 0.082 0.379 0.082 0.383 |

With the two runs of the final test below, the released code started well in 17 of 17 runs with 3 CPU cores. We looked for a cause of the bad starts on our side, with the released code:

| Diagnostic | Images processed (of 1074) | VIO ATE RMSE (m) | Restarts |
| --- | --- | --- | --- |
| 2 CPU cores and 6 GB, half speed, as on the first computer, 5 runs | all | 0.095 0.097 0.094 0.099 0.092 | none |
| 1 CPU core, real-time speed, 4 runs (5 planned; the GPU was busy) | 853 847 894 822 | 0.303 0.106 0.192 0.115 | none |

So the CPU limit alone does not explain them, and the Dockerfile with its versions (OpenCV 4, numpy 1.23.5) and the order of the images were the same on both computers.
What is left is the slower computer (Quadro P3000) itself: the solver stops after 0.04 s of wall-clock time, and we did not measure how many iterations it did there. **The cause is not known**, and nothing
points to an error of the authors. With 1 CPU core about 20 % of the images are dropped, so these runs do not meet the criterion, but the start is right.

**Match check** (`MLD2/visualTracker.py:119,134,290,307`).

- It is applied to each match alone: `kpt2_lk - kpt2_nn` has two numbers, x and y, and their signed mean is taken. We found no reading under which this is
  a distance: an error along the direction (1, -1) is never rejected. In the same file, `abs(self.cur_position - self.pre_position).mean()` has the other order.
- `docker/demo/match_check.py` runs the released tracker on V1_03_difficult and counts: 1997 of 110244 accepted matches (1.8 %) pass only because of
  this, 1487 of them in the 320 of 1073 frames where the limit is 25 px. Of these matches, 17 % are more than 3 px away from the epipolar line of the ground-truth motion, against
  3.6 % of the others. The distance from the line does not show errors along the line. This count was made on the CPU; on the GPU it was 1994 of 110271, with the same shares.
- **Rule, written before the first run:** 10 runs each at real-time speed, alternating; an effect on the failed starts is only claimed if Fisher's exact test gives p < 0.05. Result: 0 of 10
  failed starts with both versions (p = 1), so **no effect is shown**. As the released code never failed here, this test
  cannot tell if the line played a part in the failed starts of the first computer.
- Not foreseen in the rule, so only an observation: with the corrected check the VIO errors vary less (0.092 to 0.100 m against 0.092 to 0.213 m), but the trajectory after loop closure is
  worse in most runs (about 0.36 m instead of about 0.10 m). We did not look for the reason. The corrected line is therefore not a clear improvement in our runs.
- The corrected form is in `docker/suggested_fix.patch`. The image does not apply it; `-e MATCH_CHECK=corrected` uses it in a temporary copy.

**Other checks**

- `vins_estimator/src` equals VINS-Mono at commit 90dabb5 except for comments and the format of the result file, and `euroc_config.yaml` differs only in the output paths.
  The baseline and MLD2 therefore use the same estimator, with the same OpenCV 4.
- `torch.load` without `map_location` (`utils/tools.py:38`): confirmed, the tracker stops without CUDA ("Attempting to deserialize object on a CUDA device"). With `map_location` the weights load on the CPU.
- MH_01_easy and MH_05_difficult were played here from bags without the topics that the system does not use; the numbers of images and IMU messages are 3682 / 36820 and 2273 / 22721.
- The paper is still closed access: OpenAlex and Semantic Scholar list no open copy and arXiv has none, so **its EuRoC table was not compared**.

**Final test, from a fresh clone of the branch** (real-time speed, `-e RATE=1 -e RUNS=2`, one container per part):

| Part | Result | Criterion |
| --- | --- | --- |
| HPatches | repeatability 0.5950, precision 0.7559, matching score 0.3030, recall 0.4587, MMA 0.7416, homography accuracy 0.6630 | **FAIL**: homography accuracy 0.0485 below the readme (limit 0.03) |
| MH_01_easy | 0.215 0.215 m (loop 0.064 0.061) | ok |
| MH_05_difficult | 0.225 0.231 m (loop 0.180 0.179) | ok |
| V1_03_difficult | 0.094 0.096 m (loop 0.097 0.086) | ok |
| V2_02_medium | 0.121 0.121 m (loop 0.104 0.087) | ok |
| V1_03_difficult, original VINS-Mono tracker | 0.147 0.147 m (loop 0.195 0.195) | baseline |

Part B (EuRoC) passes on this computer and part A (HPatches) fails as before, so **the demo as a whole still ends with `FAIL`**. The homography accuracy was 0.6556 on the first computer; it comes from a RANSAC and can change a little.

The network took 8 to 9 ms and the whole tracker 12 to 15 ms per image (medians) when the GPU was free, and up to 88 and 97 ms when others used it; no image was dropped.

**The HPatches numbers depend on our own choices.** The readme does not give the changes made to R2D2's `extract.py`. The limit of 1024 px is R2D2's default, the resize to multiples of 4 px is ours, and so is the score
(repeatability alone). In the replication, without the limit or with a crop in place of the resize, all averages were within 0.03 of the readme. These variants were not repeated here.

Changes to the Docker files since the replication: `match_check.py`, `suggested_fix.patch`, the options `MATCH_CHECK` and `run_demo.sh match`, and one printed line with the criterion. No limit was changed.
