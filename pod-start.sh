#!/usr/bin/env bash
# Container entrypoint for the pre-built image.
# If ANTHROPIC_API_KEY is set (RunPod template env, e.g. {{ RUNPOD_SECRET_anthropic }}),
# the live call agent starts on :7860 in the background. Log: /workspace/agent.log
mkdir -p /workspace
if [ -n "${ANTHROPIC_API_KEY:-}" ] && [ "${AUTOSTART_AGENT:-1}" = "1" ]; then
  echo "starting call agent on :${PORT:-7860} (log: /workspace/agent.log)"
  nohup bash /opt/flashhead/flashhead.sh agent > /workspace/agent.log 2>&1 &
else
  echo "ANTHROPIC_API_KEY not set: start the agent later with  bash /opt/flashhead/flashhead.sh"
fi
# RunPod's stock start script: Jupyter on 8888, SSH on 22, keeps the container alive.
exec /start.sh
