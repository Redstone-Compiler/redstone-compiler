#!/usr/bin/env bash
# Regenerates the Aeneas translations in formal-aeneas/ with Charon + Aeneas,
# then checks that the checked-in files are unchanged (`--check`) or
# overwrites them. See docs/aeneas_evaluation.md for the install.
#
#   AENEAS_DIR=~/.local/aeneas/nightly-2026.12.05 formal-aeneas/extract.sh [--check]
#
# Crates and generated files:
#   crates/stage-relax -> formal-aeneas/StageRelax.lean
#   crates/exact-core  -> formal-aeneas/ExactCore.lean   (docs/exact_core_aeneas.md)
#
# AENEAS_DIR holds the `aeneas`, `charon` and `charon-driver` binaries of the
# Aeneas release `nightly-2026.12.05-7d2dc39` (Charon e24d723, Rust
# nightly-2026-11-25 with rustc-dev).
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
aeneas_dir="${AENEAS_DIR:-$HOME/.local/aeneas/nightly-2026.12.05}"
toolchain="nightly-2026-11-25"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

extract() {
  local crate="$1" llbc="$2" module="$3"
  (cd "$root/crates/$crate" &&
    PATH="$aeneas_dir:$PATH" RUSTUP_TOOLCHAIN="$toolchain" \
      charon cargo --preset=aeneas --dest-file "$work/$llbc.llbc")
  "$aeneas_dir/aeneas" -backend lean -loops-to-rec -dest "$work/out" "$work/$llbc.llbc" >/dev/null
  if [[ "${CHECK:-}" == "1" ]]; then
    diff -u "$root/formal-aeneas/$module.lean" "$work/out/$module.lean"
    echo "$module.lean is up to date"
  else
    cp "$work/out/$module.lean" "$root/formal-aeneas/$module.lean"
    echo "wrote formal-aeneas/$module.lean"
  fi
}

if [[ "${1:-}" == "--check" ]]; then CHECK=1; fi
extract stage-relax stage_relax StageRelax
extract exact-core exact_core ExactCore
