#!/usr/bin/env bash
# Copy the results from the NRP disk into data/ (from the repo root):  ./2_nrp/fetch.sh sweep_v4   (default sweep_v3)
# Safe to run mid-sweep: unfinished runs are simply not there yet, and the analysis skips them.
set -euo pipefail
cd "$(dirname "$0")/.."
NS=anl-spcnc
SWEEP=${1:-sweep_v3}
if ! kubectl -n $NS get pod loop-transfer -o jsonpath='{.status.phase}' 2>/dev/null | grep -q Running; then
  kubectl -n $NS delete pod loop-transfer --ignore-not-found
  kubectl -n $NS apply -f 2_nrp/transfer-pod.yaml
  kubectl -n $NS wait --for=condition=Ready pod/loop-transfer --timeout=300s
fi
mkdir -p data
kubectl -n $NS exec loop-transfer -- tar czf - -C /data $SWEEP | tar xzf - -C data
for d in $(find data/$SWEEP -name manifest.json -exec dirname {} \; | sort); do
  echo "$d: $(ls $d | grep -c '\.npz$') of $(grep -c '"file"' $d/manifest.json) runs"   # finished / planned
done
