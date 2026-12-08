# AWS EC2 + S3 + IAM Deployment Guide — Sugarcane v2

## 1. Store Model Weights in Amazon S3
- Create private bucket `s3://gunjan-sugarcane-models-<account-id>/`
- Upload `densenet201_sugarcane.keras`

## 2. Create Least-Privilege IAM Role for EC2
- Attach `deploy/iam_s3_policy.json` (read-only `s3:GetObject` on the model bucket).

## 3. Launch EC2 Instance (Ubuntu 24.04 / t3.medium)
- Security Group: Allow SSH (22) from your IP, HTTP (80) / API (8000) as needed.
- Pass `deploy/ec2_userdata.sh` as User Data to install Docker, pull model from S3, and start `docker compose up -d`.
