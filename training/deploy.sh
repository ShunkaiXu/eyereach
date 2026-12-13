#!/usr/bin/env bash
# Copy the trained EyeReach model to the Raspberry Pi.
#
#   bash training/deploy.sh                      # uses engg1101@172.20.10.3
#   PI=engg1101@192.168.1.50 bash training/deploy.sh
#
# It does NOT edit config.yaml and does NOT restart the server - it prints what to do.
set -euo pipefail

PI="${PI:-engg1101@172.20.10.3}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="$HERE/eyereach.pt"

if [[ ! -f "$MODEL" ]]; then
  echo "ERROR: $MODEL not found - run training/train.py first." >&2
  exit 1
fi

echo "Copying $MODEL -> $PI:gimbal/ ..."
scp -o ConnectTimeout=10 "$MODEL" "$PI:gimbal/"
echo "Done."
echo
echo "1) In config.yaml on the Pi (~/gimbal/config.yaml) set:"
echo
echo "     model_path: [yolo11n.pt, eyereach.pt]"
echo
echo "2) Restart the server:"
echo
echo "     ssh $PI '~/gimbal/run_server.sh'"
