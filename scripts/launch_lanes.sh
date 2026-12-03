#!/usr/bin/env bash
# Start the two lanes as detached jobs (they survive the end of the calling shell). Run after the tag a1-prereg exists.
#   bash scripts/launch_lanes.sh
# Gates: tag present, locked artifacts verified, report preflight on real artifacts passes. PIDs: artifacts/m2b/lane_{cpu,gpu}.pid; stdout: artifacts/m2b/lane_{cpu,gpu}.stdout
cd "$(dirname "$0")/.." || exit 1
D=artifacts/m2b
git tag --list a1-prereg | grep -q a1-prereg || { echo "tag a1-prereg missing"; exit 2; }
sha256sum -c docs/prereg/locked_artifacts.sha256 || { echo "locked artifact hash mismatch"; exit 2; }
uv run python scripts/preflight_reports.py || { echo "report preflight failed: lanes not started"; exit 3; }
setsid nohup bash scripts/lane_cpu.sh > "$D/lane_cpu.stdout" 2>&1 < /dev/null &
echo $! > "$D/lane_cpu.pid"
setsid nohup bash scripts/lane_gpu.sh > "$D/lane_gpu.stdout" 2>&1 < /dev/null &
echo $! > "$D/lane_gpu.pid"
echo "cpu lane pid $(cat $D/lane_cpu.pid), gpu lane pid $(cat $D/lane_gpu.pid)"
