#!/usr/bin/env bash
# Container entrypoint for the pre-built image.
#  - If ANTHROPIC_API_KEY is set (RunPod template env, e.g. {{ RUNPOD_SECRET_anthropic }}),
#    the live call agent starts on :7860 in the background. Log: /workspace/agent.log
#  - Idle auto-stop: the pod stops itself after IDLE_STOP_MIN minutes (default 20) with no call,
#    so a forgotten pod can't keep billing. IDLE_STOP_MIN=0 turns it off.
#    Working in Jupyter/SSH without a call? Run  touch /tmp/flashhead_activity  to reset the timer.
mkdir -p /workspace
ACTIVITY_FILE=${ACTIVITY_FILE:-/tmp/flashhead_activity}
export ACTIVITY_FILE
touch "$ACTIVITY_FILE"                       # the idle timer starts when the pod boots

if [ -n "${ANTHROPIC_API_KEY:-}" ] && [ "${AUTOSTART_AGENT:-1}" = "1" ]; then
  echo "starting call agent on :${PORT:-7860} (log: /workspace/agent.log)"
  nohup bash /opt/flashhead/flashhead.sh agent > /workspace/agent.log 2>&1 &
else
  echo "ANTHROPIC_API_KEY not set: start the agent later with  bash /opt/flashhead/flashhead.sh"
fi

IDLE_STOP_MIN=${IDLE_STOP_MIN:-20}
IDLE_STOP_SEC=${IDLE_STOP_SEC:-$((IDLE_STOP_MIN * 60))}
IDLE_CHECK_SEC=${IDLE_CHECK_SEC:-60}
if [ "$IDLE_STOP_SEC" -gt 0 ]; then
  (
    while sleep "$IDLE_CHECK_SEC"; do
      idle=$(( $(date +%s) - $(stat -c %Y "$ACTIVITY_FILE" 2>/dev/null || date +%s) ))
      if [ "$idle" -ge "$IDLE_STOP_SEC" ]; then
        echo "$(date -u) no call for $((idle / 60)) min -> stopping pod ${RUNPOD_POD_ID:-?}" >> /workspace/idle-stop.log
        if [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null; then
          runpodctl stop pod "$RUNPOD_POD_ID" >> /workspace/idle-stop.log 2>&1 && exit 0
        fi
        echo "could not stop the pod automatically (runpodctl or RUNPOD_POD_ID missing)" >> /workspace/idle-stop.log
        touch "$ACTIVITY_FILE"                 # retry after another idle period instead of every minute
      fi
    done
  ) &
  echo "idle auto-stop: pod stops after $((IDLE_STOP_SEC / 60)) min without a call (IDLE_STOP_MIN=0 disables)"
fi

# RunPod's stock start script: Jupyter on 8888, SSH on 22, keeps the container alive.
exec /start.sh
