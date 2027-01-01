#!/bin/sh
# Uses an unpacked release as a person does who has no other part of Flint.
#
# Usage: sh tools/check_release.sh <directory> <version>
set -eu

dir="$(cd "$1" && pwd)"
version="$2"
unset FLINT_STD || true
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"
PATH="$dir:$PATH"

fail() { echo "FAIL: $*" >&2; exit 1; }
# The output is shown only if the command does the wrong thing.
good() { "$@" > out.txt 2>&1 || { cat out.txt; fail "$*"; }; }
bad() { if "$@" > out.txt 2>&1; then cat out.txt; fail "no error: $*"; fi; }

for program in flint flint-check-proof; do
  [ "$(command -v $program)" = "$dir/$program" ] || fail "$program is not the one in $dir"
  case "$($program --version)" in
    "$program $version" | "$program $version ("*")") ;;
    *) fail "$program --version is $($program --version), not $version" ;;
  esac
done
[ -f "$dir/LICENSE" ] || fail "no LICENSE"

cat > main.fl <<'F'
use "std/string.fl"
use "std/env.fl" as env

fn sum_squares(n: u64) -> u64 {
  let mut total: u64 = 0
  for i in 0..n { total = total + i * i }
  total
}

fn main() with { Fs } { Fs.print_u64(sum_squares(1000)) }

test "a function" { check sum_squares(5) == 30 }

test "the library" {
  provide { Env, Ffi, Alloc } {
    let dir = env::temp_dir()
    defer { dir.free() }
    check dir.len() > 0
  }
}
F
good flint test main.fl
good flint build main.fl -o program
[ "$(./program)" = 332833500 ] || fail "the program printed $(./program)"
echo "ok: test, build and run"

cat > sums.fl <<'F'
fn sum_squares(n: u64) -> u64 {
  let mut total: u64 = 0
  for i in 0..n { total = total + i * i }
  total
}
fn main() -> u64 { sum_squares(1000) }
F
for target in arm64 arm64-linux x86_64-linux x86_64-windows wasm32; do
  good flint build sums.fl --target $target -o "sums-$target"
  [ -s "sums-$target" ] || fail "no file for $target"
done
# (These are the same on each system that the compiler runs on.)
cksum sums-*-* sums-wasm32
echo "ok: programs for each target"

cat > proof.fl <<'F'
fn next(x: u64) -> u64
  requires x < 9
  ensures result == x + 1
{ x + 1 } proof { omega }
F
sed 's/{ x + 1 }/{ x + 2 }/' proof.fl > false.fl
good flint explain --proof --emit-proof-trace trace.json proof.fl
good flint-check-proof trace.json --source proof.fl
bad flint-check-proof trace.json --source false.fl
bad flint check false.fl
echo "ok: a true contract is proved and checked, and a false one is refused"
