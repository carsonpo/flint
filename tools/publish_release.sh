#!/bin/sh
# publish_release.sh TAG FILE: adds FILE and its checksum to the release of TAG.
# The first system makes the release. Each later one adds its file to it.
set -eu
tag=$1
file=$2

if ! gh release view "$tag" >/dev/null 2>&1; then
  gh release create "$tag" --verify-tag --title "Flint $tag" --generate-notes
fi

# Keep the lines of the other systems. A failed download must not remove them.
: > SHA256SUMS.old
if gh release view "$tag" --json assets --jq '.assets[].name' | grep -qx SHA256SUMS; then
  gh release download "$tag" --pattern SHA256SUMS --output SHA256SUMS.old --clobber
fi
{
  grep -vF "  $file" SHA256SUMS.old || true
  sha256sum "$file"
} | sort -k 2 > SHA256SUMS
rm SHA256SUMS.old
cat SHA256SUMS

gh release upload "$tag" "$file" SHA256SUMS --clobber
