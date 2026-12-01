#!/usr/bin/env bash
# Progress of the sweep:  ./2_nrp/status.sh
NS=anl-spcnc
kubectl -n $NS get jobs
kubectl -n $NS get pods --no-headers | awk '{print $3}' | sort | uniq -c          # Running / Pending / Completed / Error counts
kubectl -n $NS get pods --no-headers | awk '$3=="Error" || $3=="OOMKilled" {print $1}' | head -5 | while read p; do
  echo "--- $p"; kubectl -n $NS logs "$p" --tail=5; done
