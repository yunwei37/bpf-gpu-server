#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# BPFusion environment bootstrap (Ubuntu 24.04, this kernel).
#
# The lab container is ephemeral: headers, the module compiler and the Python
# ML stack are not part of the image. This script reinstalls exactly what the
# build/bench need, and is idempotent. Run as root.
#
#   sudo tools/setup_env.sh
set -euo pipefail

KREL="$(uname -r)"
KVER="${KREL%-generic}"                       # e.g. 7.3.0-070300rc3
KBASE="${KVER%%-*}"                           # e.g. 7.3.0
# mainline tag: 7.3.0-070300rc3 -> v7.3-rc3
TAG="v${KBASE%%-*}"
case "$KBASE" in
  7.3.0) TAG="v7.3-rc3" ;;
esac
STAMP="$(echo "$KVER" | grep -oE '[0-9]{12}$' || true)"

STAMP="${STAMP:-202609132247}"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -q build-essential clang llvm libbpf-dev libelf-dev \
  zlib1g-dev kmod dwarves iproute2 tcpdump curl python3-pip python3-dev \
  software-properties-common

# Kernel headers matching the running kernel (Ubuntu mainline packages).
if [ ! -e "/lib/modules/$KREL/build" ]; then
  cd /tmp
  base="https://kernel.ubuntu.com/mainline/$TAG/amd64"
  curl -fsSLO "$base/linux-headers-${KVER}_${KVER}.${STAMP}_all.deb"
  curl -fsSLO "$base/linux-headers-${KREL}_${KVER}.${STAMP}_amd64.deb"
  dpkg -i "linux-headers-${KVER}_${KVER}.${STAMP}_all.deb" \
          "linux-headers-${KREL}_${KVER}.${STAMP}_amd64.deb"
fi

# gcc-15 provides -fmin-function-alignment=16, which this kernel's arch flags
# require; Ubuntu 24.04's default gcc-13 lacks it.
if ! command -v gcc-15 >/dev/null; then
  add-apt-repository -y ppa:ubuntu-toolchain-r/test
  apt-get update -qq
  apt-get install -y gcc-15
fi

# Python ML stack for the resident executor / bench.
python3 -m pip install --break-system-packages -q torch transformers

echo "== ready: $(gcc-15 --version | head -1) =="
python3 -c "import torch, transformers; print('torch', torch.__version__,
            'cuda', torch.cuda.is_available(), 'tf', transformers.__version__)"
