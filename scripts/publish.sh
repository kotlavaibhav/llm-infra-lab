#!/usr/bin/env bash
# One-shot helper to publish this folder as a new GitHub repo.
# Prereqs: a GitHub account + the `gh` CLI authenticated (`gh auth login`).
# Usage: ./scripts/publish.sh your-username llm-infra-lab
set -euo pipefail
USER="${1:?usage: ./scripts/publish.sh <github-username> <repo-name>}"
REPO="${2:?usage: ./scripts/publish.sh <github-username> <repo-name>}"

git init -b main
git add .
git commit -m "Initial commit: multi-GPU FSDP training on K8s + vLLM benchmark suite"
gh repo create "${USER}/${REPO}" --public --source=. --remote=origin --push
echo "done -> https://github.com/${USER}/${REPO}"
