#!/usr/bin/env bash
# From the repo root:  ./2_nrp/launch.sh                              copies 1_sim/ to the shared disk (/data/code/sim)
#                      ./2_nrp/launch.sh 2_nrp/sweep_v4_delays.yaml   copies 1_sim/, then submits the Jobs in that file
set -euo pipefail
cd "$(dirname "$0")/.."
NS=anl-spcnc
kubectl -n $NS apply -f 2_nrp/pvc.yaml                                    # no-op if the disk already exists
if ! kubectl -n $NS get pod loop-transfer -o jsonpath='{.status.phase}' 2>/dev/null | grep -q Running; then
  kubectl -n $NS delete pod loop-transfer --ignore-not-found              # old pod that finished its sleep
  kubectl -n $NS apply -f 2_nrp/transfer-pod.yaml
  kubectl -n $NS wait --for=condition=Ready pod/loop-transfer --timeout=300s
fi
kubectl -n $NS exec loop-transfer -- rm -rf /data/code/sim
kubectl -n $NS exec loop-transfer -- mkdir -p /data/code
kubectl -n $NS cp 1_sim loop-transfer:/data/code/sim
kubectl -n $NS exec loop-transfer -- ls /data/code/sim                     # should list sweep.py, toy_example.py
if [ $# -gt 0 ]; then                                                   # submit only the sweep file you name
  kubectl -n $NS apply -f "$1"
  kubectl -n $NS get jobs
fi
