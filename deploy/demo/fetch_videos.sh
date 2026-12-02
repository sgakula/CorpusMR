#!/usr/bin/env bash
# fetch_videos.sh LIST_URL DIR: download the videos of a list (lines "name bytes url") into DIR, skipping complete ones.
set -euo pipefail
list=$(mktemp); trap 'rm -f "$list"' EXIT
curl -fsSL "$1" -o "$list"
mkdir -p "$2"; cd "$2"
one() {
  [ "$(stat -c %s "$1" 2>/dev/null || echo 0)" = "$2" ] && return 0
  curl -fsS --retry 3 -o ".$1.part" "$3" && [ "$(stat -c %s ".$1.part")" = "$2" ] && mv ".$1.part" "$1" || { echo "failed: $1"; return 1; }
}
export -f one
xargs -P 8 -L 1 bash -c 'one "$@"' _ < "$list" || { echo "Some downloads failed; run again (finished videos are skipped)."; exit 1; }
