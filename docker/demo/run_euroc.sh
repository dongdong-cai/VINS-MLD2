#!/bin/bash
# One EuRoC run: run_euroc.sh <bag> <mld2|vins> <run_dir>
# Same nodes as in the readme: authors' euroc.launch, tracker, rosbag play (no RViz).
set -eo pipefail
bag=$1 tracker=$2 run=$3
rate=${RATE:-0.5}
repo=/opt/catkin_ws/src/VINS_MLD2
source /opt/catkin_ws/devel/setup.bash
mkdir -p "$run/pose_graph"
export ROS_HOME=$run/ros ROSCONSOLE_STDOUT_LINE_BUFFERED=1
pids=()
cleanup() {
    kill -INT "${pids[@]}" 2>/dev/null || true
    sleep 3
    kill -KILL "${pids[@]}" 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT

# The authors' configuration; only output paths and the display are changed
# (and adaptive_call, false in the authors' file, if ADAPTIVE=true).
sed -e "s|^output_path:.*|output_path: \"$run\"|" \
    -e "s|^pose_graph_save_path:.*|pose_graph_save_path: \"$run/pose_graph/\"|" \
    "$repo/VINS-Mono/config/euroc/euroc_config.yaml" > "$run/vins.yaml"
sed -e 's|^show_img *:.*|show_img : false|' \
    -e "s|^adaptive_call *:.*|adaptive_call : ${ADAPTIVE:-false}|" "$repo/MLD2/config/EuRoc.yaml" > "$run/mld2.yaml"

# MATCH_CHECK=corrected: a test of ours, not the released code. The four lines of
# docker/suggested_fix.patch are changed in a temporary copy of MLD2/.
mld2=$repo/MLD2
if [ "${MATCH_CHECK:-released}" = corrected ]; then
    mld2=$(mktemp -d)/MLD2
    cp -r "$repo/MLD2" "$mld2"
    patch -s -d "$mld2/.." -p1 < /opt/demo/suggested_fix.patch
    echo "[euroc] MATCH_CHECK=corrected: changed copy of visualTracker.py, not the released file"
fi

roscore > "$run/roscore.log" 2>&1 & pids+=($!)
until rostopic list > /dev/null 2>&1; do sleep 0.5; done
roslaunch vins_estimator euroc.launch "config_path:=$run/vins.yaml" \
    > "$run/estimator.log" 2>&1 & pids+=($!)
if [ "$tracker" = mld2 ]; then
    (cd "$mld2" && exec python3 feature_tracker.py --mld2 "$run/mld2.yaml") \
        > "$run/tracker.log" 2>&1 & pids+=($!)
else
    rosrun feature_tracker feature_tracker "_config_file:=$run/vins.yaml" \
        "_vins_folder:=$repo/VINS-Mono/config/../" > "$run/tracker.log" 2>&1 & pids+=($!)
fi
ready() {
    rostopic info /cam0/image_raw 2>/dev/null | grep -q feature_tracker &&
        rostopic info /feature_tracker/feature 2>/dev/null | grep -q vins_estimator &&
        rostopic info /vins_estimator/odometry 2>/dev/null | grep -q pose_graph
}
for _ in $(seq 60); do ready && break; sleep 1; done
ready || { echo "[euroc] the nodes did not start; see $run"; exit 1; }
sleep 2
rosbag play --quiet --queue=1000 -r "$rate" "$bag" --topics /cam0/image_raw /imu0 \
    > "$run/play.log" 2>&1
# Wait until the estimator has worked off its queue.
last=-1
while size=$(stat -c %s "$run/vins_result_no_loop.txt"); [ "$size" != "$last" ]; do
    last=$size; sleep 4
done
