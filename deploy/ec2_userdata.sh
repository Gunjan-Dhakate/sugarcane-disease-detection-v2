#!/bin/bash
set -euo pipefail

apt-get update -y
apt-get install -y docker.io docker-compose-v2 awscli git
systemctl enable --now docker

mkdir -p /opt/sugarcane-v2/models
# Replace with your S3 bucket and GitHub repo URL
# aws s3 cp s3://gunjan-sugarcane-models/densenet201_sugarcane.keras /opt/sugarcane-v2/models/
# git clone https://github.com/Gunjan-Dhakate/sugarcane-v2.git /opt/sugarcane-v2/app
# cd /opt/sugarcane-v2/app && docker compose up -d --build
