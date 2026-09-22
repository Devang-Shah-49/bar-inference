#!/usr/bin/env bash
# Run from the isolated data directory so relative exporter output is predictable.
set -euo pipefail
if [[ $# -ne 3 ]]; then
  printf 'Usage: %s ENGINE_DIR DATA_DIR REPLAY.sdfz\n' "$0" >&2
  exit 2
fi
engine_dir="$(realpath -- "$1")"
data_dir="$(realpath -- "$2")"
replay_path="$(realpath -- "$3")"
[[ -x "$engine_dir/spring-headless" ]] || { printf 'Missing spring-headless executable\n' >&2; exit 1; }
[[ -d "$data_dir" && -f "$replay_path" ]] || { printf 'Missing data directory or replay\n' >&2; exit 1; }
cd "$data_dir"
exec "$engine_dir/spring-headless" \
  --write-dir "$data_dir" \
  --isolation-dir "$data_dir" \
  --only-local "$replay_path"
