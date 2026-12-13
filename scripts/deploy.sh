#!/usr/bin/env bash
# Deploy the Support Copilot app + API as one environment, with an automatic rollback.
#
#   scripts/deploy.sh staging                       # local image support-copilot:latest
#   scripts/deploy.sh prod ghcr.io/<owner>/support-copilot:v0.4.0
#   scripts/deploy.sh prod --rollback               # back to the previously deployed image
#
# Environments: dev = `docker compose up` / `make app`; staging and prod = deploy/<env>.env
# (ports, monitoring), each a separate compose project with its own ticket database.
#
# Every deploy tags the image as support-copilot:<env>-current and keeps the one it replaces
# as <env>-previous. After `up`, /health must answer status "ok" (models loaded) for this
# environment within HEALTH_TIMEOUT seconds; otherwise the previous image is redeployed.
set -euo pipefail

ENV_NAME=${1:?usage: scripts/deploy.sh <staging|prod> [image|--rollback]}
TARGET=${2:-support-copilot:latest}
cd "$(dirname "$0")/.."

ENV_FILE="deploy/${ENV_NAME}.env"
[[ -f "$ENV_FILE" ]] || { echo "unknown environment: $ENV_NAME (no $ENV_FILE)" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
PROJECT="copilot-${ENV_NAME}"
CURRENT="support-copilot:${ENV_NAME}-current"
PREVIOUS="support-copilot:${ENV_NAME}-previous"
HEALTH_TIMEOUT=${HEALTH_TIMEOUT:-120}
HISTORY="deploy/history-${ENV_NAME}.log"

# The API refuses to start without a key: take it from the shell, else from .env.
if [[ -z "${COPILOT_API_KEY:-}" && -f .env ]]; then
  COPILOT_API_KEY=$(grep -E '^COPILOT_API_KEY=' .env | tail -1 | cut -d= -f2- || true)
fi
[[ -n "${COPILOT_API_KEY:-}" ]] || { echo "COPILOT_API_KEY is not set (shell or .env)" >&2; exit 2; }
export COPILOT_API_KEY

services=(app api)
profiles=()
if [[ "${MONITORING:-0}" == "1" ]]; then
  services+=(prometheus grafana)
  profiles=(--profile monitoring)
fi

compose() {
  COPILOT_IMAGE="$CURRENT" docker compose -p "$PROJECT" --env-file "$ENV_FILE" ${profiles[@]+"${profiles[@]}"} "$@"
}

healthy() {
  local deadline=$((SECONDS + HEALTH_TIMEOUT)) body
  while (( SECONDS < deadline )); do
    body=$(curl -fsS "http://127.0.0.1:${API_PORT}/health" 2>/dev/null || true)
    if [[ "$body" == *'"status":"ok"'* && "$body" == *"\"environment\":\"${ENV_NAME}\""* ]]; then
      echo "health: $body"
      return 0
    fi
    sleep 3
  done
  echo "health check failed after ${HEALTH_TIMEOUT}s; last answer: ${body:-none}" >&2
  return 1
}

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $ENV_NAME $*" | tee -a "$HISTORY"; }

if [[ "$TARGET" == "--rollback" ]]; then
  docker image inspect "$PREVIOUS" >/dev/null 2>&1 || { echo "no previous image for $ENV_NAME" >&2; exit 1; }
  docker tag "$CURRENT" "support-copilot:${ENV_NAME}-rolledback"
  docker tag "$PREVIOUS" "$CURRENT"
  compose up -d --no-build "${services[@]}"
  healthy && log "rollback ok -> $(docker image inspect -f '{{.Id}}' "$CURRENT" | cut -c8-19)"
  exit $?
fi

[[ "$TARGET" == */* ]] && docker pull "$TARGET"      # registry image (e.g. ghcr.io/...)
docker image inspect "$TARGET" >/dev/null

if docker image inspect "$CURRENT" >/dev/null 2>&1; then
  docker tag "$CURRENT" "$PREVIOUS"
fi
docker tag "$TARGET" "$CURRENT"
echo "deploying $TARGET to $ENV_NAME (app :$APP_PORT, api :$API_PORT)"
# Inside `if`, a failing `up` (container cannot start) does not abort the script under
# `set -e`: it takes the same rollback path as a failed health check.
if compose up -d --no-build --force-recreate "${services[@]}" && healthy; then
  log "deploy ok $TARGET"
  exit 0
fi

log "deploy FAILED $TARGET"
if docker image inspect "$PREVIOUS" >/dev/null 2>&1; then
  echo "rolling back $ENV_NAME to the previous image" >&2
  docker tag "$PREVIOUS" "$CURRENT"
  compose up -d --no-build --force-recreate "${services[@]}"
  healthy && log "automatic rollback ok"
fi
exit 1
