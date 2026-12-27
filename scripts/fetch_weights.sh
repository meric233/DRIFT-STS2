#!/usr/bin/env bash
# Download the two public SpireNet checkpoints selected for DRIFT-STS2.
set -euo pipefail

destination="${1:-checkpoints}"
mkdir -p "$destination"

verify() {
  local path="$1"
  local expected="$2"
  local actual
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$path" | awk '{print $1}')"
  else
    actual="$(shasum -a 256 "$path" | awk '{print $1}')"
  fi
  if [[ "$actual" != "$expected" ]]; then
    echo "SHA-256 mismatch for $path" >&2
    echo "expected: $expected" >&2
    echo "actual:   $actual" >&2
    return 1
  fi
}

fetch() {
  local filename="$1"
  local expected="$2"
  local path="$destination/$filename"
  local url="https://github.com/YuuLuo/spirenet/releases/download/v2.1/$filename"

  if [[ ! -f "$path" ]]; then
    echo "Downloading $filename"
    curl --fail --location --retry 3 --output "$path.part" "$url"
    mv "$path.part" "$path"
  fi
  verify "$path" "$expected"
  echo "Verified $filename"
}

fetch IRONCLAD-S49-v41954-ema.pt \
  7834cb9f99c75aaee9eb7b919f4fcf1b2ed443b529907e9d014df23ee33fc686
fetch SILENT-S35v3-v133333-ema.pt \
  b3b7951fce2e4c98fad5dbe3165e62cd116ed1bb883838f62853fc3ed594c3dc
