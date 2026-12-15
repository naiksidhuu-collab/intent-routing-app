#!/usr/bin/env bash
# Starts the app and, best effort, makes port 5000 public. Called by the dev container on every start.
cd "$(dirname "$0")"
nohup python app.py > app.log 2>&1 < /dev/null &
for i in $(seq 1 90); do curl -s -m 2 localhost:5000/health > /dev/null && break; sleep 2; done
gh codespace ports visibility 5000:public -c "$CODESPACE_NAME" >> app.log 2>&1 || true
