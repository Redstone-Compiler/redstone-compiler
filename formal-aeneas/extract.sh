#!/usr/bin/env bash
# Regenerates formal-aeneas/StageRelax.lean from crates/stage-relax with
# Charon + Aeneas, then checks that the checked-in file is unchanged
# (`--check`) or overwrites it. See docs/aeneas_evaluation.md for the install.
#
#   AENEAS_DIR=~/.local/aeneas/nightly-2026.12.05 formal-aeneas/extract.sh [--check]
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

(cd "$root/crates/stage-relax" &&
  PATH="$aeneas_dir:$PATH" RUSTUP_TOOLCHAIN="$toolchain" \
    charon cargo --preset=aeneas --dest-file "$work/stage_relax.llbc")
"$aeneas_dir/aeneas" -backend lean -loops-to-rec -dest "$work/out" "$work/stage_relax.llbc" >/dev/null

if [[ "${1:-}" == "--check" ]]; then
  diff -u "$root/formal-aeneas/StageRelax.lean" "$work/out/StageRelax.lean"
  echo "StageRelax.lean is up to date"
else
  cp "$work/out/StageRelax.lean" "$root/formal-aeneas/StageRelax.lean"
  echo "wrote formal-aeneas/StageRelax.lean"
fi
