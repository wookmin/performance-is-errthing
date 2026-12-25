#!/usr/bin/env bash
set -eu
bash "$(dirname "$0")/../scaling-project.sh" wildlife_f23 "64 128 256 513" "12 14" 0.02 23
