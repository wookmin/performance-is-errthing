#!/usr/bin/env bash
set -eu
bash "$(dirname "$0")/../scaling-project.sh" wildlife "64 128 256 513 1027" "0 1" 0.01 null
