#!/bin/sh
# Builds the Flint documentation site (https://flintlang.sh) as pure static assets,
# or checks the docs.
#
#   docs/site/build.sh                build static site into docs/site/dist
#   docs/site/build.sh --out DIR      build into DIR
#   docs/site/build.sh --check        check links and anchors, and compile every Flint sample
#
# Set MOTE_BIN to override the mote compiler path (defaults to `mote` on PATH).
set -eu

here=$(cd "$(dirname "$0")" && pwd)
mote="${MOTE_BIN:-$(command -v mote 2>/dev/null || echo mote)}"
out="$here/dist"
check=0

while [ $# -gt 0 ]; do
  case "$1" in
    --check) check=1 ;;
    --out) shift; out="$1" ;;
    *) echo "build.sh: unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done

if command -v bun >/dev/null 2>&1; then js=bun
elif command -v node >/dev/null 2>&1; then js=node
else echo "build.sh: needs bun or node to run build.mjs" >&2; exit 2
fi

if [ "$check" = 1 ]; then
  exec "$js" "$here/build.mjs" --check
fi

if [ ! -x "$mote" ]; then
  echo "build.sh: no mote compiler at $mote (set MOTE_BIN or install mote on PATH)" >&2
  exit 2
fi

"$js" "$here/build.mjs" --mote "$mote"
"$mote" check "$here/app.mote"
"$mote" build "$here/app.mote" --out "$out"
"$js" "$here/build.mjs" --finish "$out"
