#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SAM2_DIR="${ROOT_DIR}/third_party/sam2"
CKPT_DIR="${SAM2_DIR}/checkpoints"
CKPT_URL="https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt"
CKPT_PATH="${CKPT_DIR}/sam2.1_hiera_tiny.pt"

if [[ ! -d "${SAM2_DIR}" ]]; then
  git clone https://github.com/facebookresearch/sam2.git "${SAM2_DIR}"
fi

mkdir -p "${CKPT_DIR}"
if [[ ! -f "${CKPT_PATH}" ]]; then
  if command -v wget >/dev/null 2>&1; then
    wget -O "${CKPT_PATH}" "${CKPT_URL}"
  elif command -v curl >/dev/null 2>&1; then
    curl -L "${CKPT_URL}" -o "${CKPT_PATH}"
  else
    echo "Please install wget or curl to download SAM2 checkpoints."
    exit 1
  fi
fi

echo "SAM2 repo: ${SAM2_DIR}"
echo "SAM2 checkpoint: ${CKPT_PATH}"
