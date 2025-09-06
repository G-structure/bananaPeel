#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="assets/images"
COUNT="${1:-5}"
mkdir -p "$OUT_DIR"

echo "Fetching ${COUNT} synthetic faces from thispersondoesnotexist.com ..."
for i in $(seq 1 "$COUNT"); do
  fname="${OUT_DIR}/face_${i}.jpg"
  echo "-> $fname"
  # Fetch a synthetic face; retry up to 3 times
  n=0
  until curl -fsSL --retry 3 --connect-timeout 10 "https://thispersondoesnotexist.com/" -o "$fname"; do
    n=$((n+1))
    if [ "$n" -ge 3 ]; then
      echo "Failed to download $fname after 3 attempts" >&2
      break
    fi
    sleep 1
  done
done
echo "Done. Images saved in $OUT_DIR"

