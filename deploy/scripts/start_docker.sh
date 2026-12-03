#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/home/ubuntu/app"
ENV_FILE="/etc/mlops-mini-project.env"
CONTAINER_NAME="mlops-mini-project"

if [[ ! -f "$ENV_FILE" ]]; then
    echo "Missing protected environment file: $ENV_FILE" >&2
    exit 1
fi

cd "$APP_DIR"
sudo docker build --tag "$CONTAINER_NAME:latest" .
if sudo docker ps -a --format '{{.Names}}' | grep -Fxq "$CONTAINER_NAME"; then
    sudo docker rm --force "$CONTAINER_NAME"
fi
sudo docker run --detach \
    --restart unless-stopped \
    --name "$CONTAINER_NAME" \
    --env-file "$ENV_FILE" \
    --publish 5000:5000 \
    "$CONTAINER_NAME:latest"
