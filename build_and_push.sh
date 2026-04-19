#!/bin/bash
# Build the LeRobot training container and push to Amazon ECR.
set -euo pipefail

REPO_NAME="lerobot-training"
TAG="latest"

while [[ $# -gt 0 ]]; do
  case $1 in
    --region)   REGION="$2"; shift 2 ;;
    --repo)     REPO_NAME="$2"; shift 2 ;;
    --tag)      TAG="$2"; shift 2 ;;
    *) echo "Usage: $0 [--region REGION] [--repo NAME] [--tag TAG]"; exit 1 ;;
  esac
done

REGION="${REGION:-$(aws configure get region)}"
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
IMAGE_URI="${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com/${REPO_NAME}:${TAG}"

echo "Building ${IMAGE_URI}"

# Create ECR repo if needed
aws ecr describe-repositories --repository-names "$REPO_NAME" --region "$REGION" &>/dev/null || \
  aws ecr create-repository --repository-name "$REPO_NAME" --region "$REGION" > /dev/null

# Login, build, push
aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin \
  "${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com"

docker build -t "${REPO_NAME}:${TAG}" -f docker/Dockerfile docker/
docker tag "${REPO_NAME}:${TAG}" "$IMAGE_URI"
docker push "$IMAGE_URI"

echo ""
echo "Pushed: ${IMAGE_URI}"
