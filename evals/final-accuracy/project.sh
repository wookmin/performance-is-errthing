#!/usr/bin/env bash
set -eu
cp -R "$(dirname "$0")/../../skills/performance-is-errthing/examples/detectron2/." .
log=output/metrics.json
last="$(tail -n 1 "$log")"
{ sed '$d' "$log"; printf '%s' "${last:0:200}"; } > cut.json
mv cut.json "$log"
