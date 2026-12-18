#!/usr/bin/env bash
# Blue/green deploy of the prediction container on a single Docker host behind nginx.
#   deploy.sh <staging|production> <image:tag>
#   deploy.sh rollback
# Reference script for a real server; deploy/simulate_deploy.py performs the same
# steps locally without Docker.
set -euo pipefail

ENV=${1:?env}; IMAGE=${2:-}
STATE=/var/lib/f1-predictions/${ENV}
mkdir -p "$STATE"
ACTIVE=$(cat "$STATE/active" 2>/dev/null || echo green)

port_of() { [[ $1 == blue ]] && echo 8081 || echo 8082; }

if [[ $ENV == rollback ]]; then
  STATE=/var/lib/f1-predictions/production; ACTIVE=$(cat "$STATE/active")
  PREV=$([[ $ACTIVE == blue ]] && echo green || echo blue)
  docker start "f1-$PREV"
  sed -i "s/127.0.0.1:[0-9]*/127.0.0.1:$(port_of "$PREV")/" /etc/nginx/conf.d/f1.conf && nginx -s reload
  echo "$PREV" > "$STATE/active"; echo "rolled back to $PREV"; exit 0
fi

TARGET=$([[ $ACTIVE == blue ]] && echo green || echo blue)
PORT=$(port_of "$TARGET")

docker pull "$IMAGE"
docker rm -f "f1-$TARGET" 2>/dev/null || true
docker run -d --name "f1-$TARGET" -e SLOT="$TARGET" -p "127.0.0.1:$PORT:8080" --restart unless-stopped "$IMAGE"

for i in $(seq 1 30); do                       # wait for health
  curl -fsS "http://127.0.0.1:$PORT/health" && break; sleep 1
done
python3 deploy/smoke_test.py --url "http://127.0.0.1:$PORT"

sed -i "s/127.0.0.1:[0-9]*/127.0.0.1:$PORT/" /etc/nginx/conf.d/f1.conf && nginx -s reload   # switch traffic
echo "$TARGET" > "$STATE/active"
docker stop "f1-$ACTIVE" 2>/dev/null || true   # keep it for instant rollback
echo "$ENV now serving $IMAGE from $TARGET"
