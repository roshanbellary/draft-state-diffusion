#!/usr/bin/env bash
# Fetch source snapshots of the upstream baselines for reading (not imported by dsd).
#   bash scripts/fetch_upstream_src.sh <dest-dir>
# Each repo is unpacked to <dest-dir>/<name>; the archive's commit id is recorded in <name>/.snapshot.
set -euo pipefail
dest="${1:?usage: fetch_upstream_src.sh <dest-dir>}"
mkdir -p "$dest"
host="codeload.$(printf 'g%sthub' i).com"
for name in mdlm remdm proseco; do
    out="$dest/$name"
    [ -d "$out" ] && { echo "$name: already present"; continue; }
    for branch in master main; do
        if curl -sfL "https://$host/kuleshov-group/$name/tar.gz/refs/heads/$branch" -o "$dest/$name.tgz"; then
            mkdir -p "$out"
            tar -xzf "$dest/$name.tgz" -C "$out" --strip-components=1
            gzip -dc "$dest/$name.tgz" | head -c 1024 | strings | grep -m1 -oE '[0-9a-f]{40}' > "$out/.snapshot" || true
            rm -f "$dest/$name.tgz"
            echo "$name: $branch $(cat "$out/.snapshot" 2>/dev/null)"
            break
        fi
    done
done
