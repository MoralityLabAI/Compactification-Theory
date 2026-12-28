#!/usr/bin/env bash
set -euo pipefail
# Reproducible headless OpenBW + OpenBW/bwapi builder for COMPACT-SC-01 (The Pluto Challenge).
# Requires user-supplied Brood War MPQ assets in OPENBW_MPQ_DIR (StarDat.mpq, BrooDat.mpq, patch_rt.mpq).

WORK_DIR="${1:-$HOME/openbw-headless}"
mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

if [ ! -d openbw ]; then
  git clone https://github.com/OpenBW/openbw.git openbw
fi
git -C openbw checkout 4b046d5f65302b10cb0a745f0fecd37ec85b20a8

if [ ! -d bwapi ]; then
  git clone https://github.com/OpenBW/bwapi.git bwapi
fi
git -C bwapi checkout 38343b0263e7de72f4a7ab66d897a879b4a97802

cmake -S bwapi -B bwapi/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DOPENBW_DIR="$WORK_DIR/openbw" \
  -DOPENBW_ENABLE_UI=OFF
cmake --build bwapi/build -j"$(nproc)"

echo "Built headless OpenBW/BWAPI in $WORK_DIR/bwapi/build"
echo "Export OPENBW_BIN=$WORK_DIR/bwapi/build/bin/BWAPILauncher"
echo "Export OPENBW_MPQ_DIR=/path/to/your/broodwar_mpqs"
