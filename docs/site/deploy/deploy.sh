#!/bin/sh
# Builds, JS-parse-verifies, and deploys Flint docs (https://flintlang.sh)
# to Cloudflare Workers Static Assets.
#
# Usage:
#   sh docs/site/deploy/deploy.sh [--dry-run]
#
# Environment:
#   MOTE_BIN               path to mote compiler binary (default: `mote` on PATH)
#   CLOUDFLARE_API_TOKEN   Cloudflare API token with Workers Scripts Edit + Zone/Custom Domain permissions
#   CLOUDFLARE_ACCOUNT_ID  Cloudflare Account ID
set -eu

DEPLOY_DIR="$(cd "$(dirname "$0")" && pwd)"
SITE_DIR="$(cd "$DEPLOY_DIR/.." && pwd)"
DIST_DIR="$SITE_DIR/dist"
DRY=""

for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY="--dry-run" ;;
    *) echo "Unknown flag: $arg" >&2; exit 2 ;;
  esac
done

echo "=== Checking & building Flint docs site ==="
"$SITE_DIR/build.sh" --check
rm -rf "$DIST_DIR"
MOTE_URL="${MOTE_URL:-https://flintlang.sh}" "$SITE_DIR/build.sh" --out "$DIST_DIR"

echo "=== JS parse verification ==="
bun -e '
  import { existsSync, readFileSync } from "node:fs";
  const dir = process.argv[1];
  const tr = new Bun.Transpiler({ loader: "js" });
  if (existsSync(`${dir}/index.html`)) {
    const html = readFileSync(`${dir}/index.html`, "utf8");
    for (const m of html.matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/g)) {
      if (/application\/json/.test(m[1])) continue;
      tr.scan(m[2]);
    }
  }
  console.log("[parse ok] flint-docs");
' "$DIST_DIR"

echo "=== Deploying flint-docs ${DRY:+(dry-run)} ==="
if ! (cd "$DEPLOY_DIR" && wrangler deploy $DRY); then
  if [ -n "$DRY" ]; then
    exit 1
  fi
  echo "=== Retrying deploy (first-time Worker propagation) ==="
  sleep 2
  (cd "$DEPLOY_DIR" && wrangler deploy)
fi
