#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$PROJECT_ROOT/analysis/watergap_sensitivity_2026-10-28"

download_in_parts() {
  local target="$1"
  local url="$2"
  local total_bytes="$3"
  local expected_md5="$4"
  local workers="${5:-8}"
  local parts_dir="${target}.parts"
  local chunk_size=$(( (total_bytes + workers - 1) / workers ))

  if [[ -f "$target" ]] && [[ "$(md5 -q "$target")" == "$expected_md5" ]]; then
    echo "Verified existing file: $(basename "$target")"
    return
  fi

  if [[ -f "$target" ]]; then
    mv "$target" "${target}.serial.partial"
  fi
  mkdir -p "$parts_dir"

  local pids=()
  for ((i=0; i<workers; i++)); do
    local start=$(( i * chunk_size ))
    local end=$(( start + chunk_size - 1 ))
    if (( start >= total_bytes )); then
      break
    fi
    if (( end >= total_bytes )); then
      end=$(( total_bytes - 1 ))
    fi
    local part
    part=$(printf "%s/part_%03d" "$parts_dir" "$i")
    local expected_size=$(( end - start + 1 ))
    if [[ -f "$part" ]] && [[ "$(wc -c < "$part" | tr -d ' ')" == "$expected_size" ]]; then
      continue
    fi
    curl -L --fail --silent --show-error --retry 6 --retry-delay 3 \
      --range "${start}-${end}" --output "$part" "$url" &
    pids+=("$!")
  done

  local pid
  for pid in "${pids[@]}"; do
    wait "$pid"
  done

  local assembled="${target}.assembling"
  find "$parts_dir" -type f -name 'part_*' -print0 | sort -z | xargs -0 cat > "$assembled"
  local actual_bytes
  actual_bytes=$(wc -c < "$assembled" | tr -d ' ')
  if [[ "$actual_bytes" != "$total_bytes" ]]; then
    echo "Size mismatch for $(basename "$target"): expected $total_bytes, got $actual_bytes" >&2
    exit 1
  fi
  local actual_md5
  actual_md5=$(md5 -q "$assembled")
  if [[ "$actual_md5" != "$expected_md5" ]]; then
    echo "Checksum mismatch for $(basename "$target"): expected $expected_md5, got $actual_md5" >&2
    exit 1
  fi
  mv "$assembled" "$target"
  echo "Downloaded and verified: $(basename "$target")"
}

download_in_parts \
  "$ROOT/raw/histsoc/watergap22e_gswp3-w5e5_ptotww_histsoc_monthly_1901_2019.nc" \
  "https://api.gude.uni-frankfurt.de/api/core/bitstreams/d5ca68a5-3130-4867-8ea5-58a2a7d5dfc8/content" \
  334551446 \
  126351ec166edca6fcd3f86ddb3063d7 \
  8 &
pid_withdrawal=$!

download_in_parts \
  "$ROOT/raw/naturalized/watergap22e_gswp3-w5e5_dis_nosoc_monthly_1901_2019.nc" \
  "https://api.gude.uni-frankfurt.de/api/core/bitstreams/6da70244-3a28-4257-8706-82a280964cb8/content" \
  375466616 \
  ecfbf37efe6e218d274fcaa481e8da37 \
  8 &
pid_discharge=$!

wait "$pid_withdrawal"
wait "$pid_discharge"

echo "Both WaterGAP source files passed the official MD5 checksums."
