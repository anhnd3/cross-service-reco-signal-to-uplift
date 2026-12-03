#!/usr/bin/env bash
# Watcher (start detached: setsid nohup bash scripts/queue_watch.sh <queue-pid> ...). Waits for the serial queue to exit. If it stopped at a failed core test stage
# (queue_serial.finished exists and ALERT_queue.md says QUEUE STOPPED) it starts scripts/queue_serial_cont.sh (detached); if the queue finished normally it does nothing.
cd "$(dirname "$0")/.." || exit 1
PID=${1:?queue pid}
D=artifacts/m2b; ALERT=ALERT_queue.md
[[ -n ${QUEUE_MOCK_DIR:-} ]] && { D=$QUEUE_MOCK_DIR/m2b; ALERT=$QUEUE_MOCK_DIR/ALERT_queue.md; }
W=$D/queue_watch.log
echo "$(date +%T) watcher $$ waiting for queue pid $PID" >> "$W"
while kill -0 "$PID" 2>/dev/null; do sleep ${WATCH_INT:-30}; done
sleep 2
if [[ -f $D/queue_serial.finished ]] && grep -q 'QUEUE STOPPED' "$ALERT" 2>/dev/null; then
  echo "$(date +%T) queue stopped at a failed test stage: starting queue_serial_cont.sh" >> "$W"
  setsid nohup bash scripts/queue_serial_cont.sh > "$D/queue_serial_cont.stdout" 2>&1 < /dev/null &
  echo "$(date +%T) continuation pid $!" >> "$W"
else
  echo "$(date +%T) queue exited without a stop alert (finished=$([[ -f $D/queue_serial.finished ]] && echo yes || echo no)): nothing to do" >> "$W"
fi
