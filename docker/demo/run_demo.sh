#!/bin/bash
# run_demo.sh [all | hpatches | euroc [sequence ...] | match [sequence]]; options in docker/Dockerfile.demo
set -eo pipefail
what=${1:-all}
shift || true
seqs=("$@")
[ ${#seqs[@]} -gt 0 ] || seqs=(MH_01_easy MH_05_difficult V1_03_difficult V2_02_medium)
data=${DATA:-/data} out=${OUT:-/out}
truth=/opt/catkin_ws/src/VINS_MLD2/VINS-Mono/benchmark_publisher/config
status=0
suffix=; [ "${MATCH_CHECK:-released}" = released ] || suffix=-$MATCH_CHECK
[ -w "$out" ] || { echo "[demo] $out is not writable; add --user \"\$(id -u):\$(id -g)\""; exit 2; }
HOME=$(mktemp -d); export HOME

if [ "$what" = all ] || [ "$what" = hpatches ]; then
    hpatches_eval.py "$data/hpatches-sequences-release" --json "$out/hpatches.json" || status=1
fi
if [ "$what" = match ]; then              # a count, not a criterion
    source /opt/ros/noetic/setup.bash
    seq=${1:-V1_03_difficult}
    exec match_check.py "$data/$seq.bag" "$truth/$seq/data.csv" --json "$out/match_$seq.json"
fi
if [ "$what" = all ] || [ "$what" = euroc ]; then
    source /opt/ros/noetic/setup.bash
    echo "[demo] criterion of each MLD2 run: every second image processed, no restart of the" \
         "estimator, at least 90 % of the time covered, ATE RMSE (vio) at most 0.5 m"
    for seq in "${seqs[@]}"; do
        images=$(rosbag info -y -k topics "$data/$seq.bag" | grep -A2 /cam0/image_raw |
                 sed -n 's/.*messages: *//p')
        for tracker in ${TRACKERS:-mld2 vins}; do
            for n in $(seq "${RUNS:-1}"); do
                run=$out/${seq}_${tracker}${suffix}_$(date +%H%M%S)_$n
                mkdir -p "$run"
                echo "[demo] $run, rate ${RATE:-0.5}, load $(cut -d' ' -f1-3 /proc/loadavg)"
                timeout 1800 run_euroc.sh "$data/$seq.bag" "$tracker" "$run" || status=1
                if ! eval_ate.py "$run" "$truth/$seq/data.csv" "$images"; then
                    # The original tracker is only the baseline.
                    [ "$tracker" = vins ] || status=1
                fi
            done
        done
    done
fi
[ $status = 0 ] && echo "[demo] RESULT: PASS" || echo "[demo] RESULT: FAIL"
exit $status
