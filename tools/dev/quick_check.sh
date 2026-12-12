#!/usr/bin/env bash
# Pre-merge check for the Lean + exact-placer loop (see docs/dev_loop.md).
#
#   tools/dev/quick_check.sh            # Lean build, site-export, fast cargo subset
#   tools/dev/quick_check.sh --full     # ... and the whole `local_placer::exact` filter
#   tools/dev/quick_check.sh --no-lean  # cargo only
#   tools/dev/quick_check.sh --no-cargo # Lean only
#   tools/dev/quick_check.sh -- --nocapture   # extra libtest args after --
#
# Environment:
#   CPU_LOCK=<path>          take this flock(2) lock around the heavy steps
#   CARGO_TARGET_DIR=<dir>   shared cargo target dir (recommended, see the doc)
#   LAKE_SEED=<formal dir>   if formal/.lake is absent, APFS-clone <dir>/.lake into it
#                            (copy-on-write, no shared writes; see the doc)
#   QUICK_FILTER=<filter>    cargo test filter (default local_placer::exact)
#   CARGO_INCREMENTAL=1      inherited; incremental release rebuild 29 s -> 3.5 s,
#                            not for timing measurements (see the doc)
#
# Release mode only. Files the tests rewrite under test/ are restored at the end.
set -euo pipefail

root=$(git rev-parse --show-toplevel)
cd "$root"

mode=quick
lean=1
cargo_on=1
extra=()
while [ $# -gt 0 ]; do
  case "$1" in
    --full) mode=full ;;
    --quick) mode=quick ;;
    --no-lean) lean=0 ;;
    --no-cargo) cargo_on=0 ;;
    --) shift; extra=("$@"); break ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done

filter=${QUICK_FILTER:-local_placer::exact}

# Exhaustive preservation checks that take >= 14 s each (measured times in
# docs/dev_loop.md). They are correctness checks, so they stay in --full and in
# the merge gate; the quick loop skips them. Each name is a `--skip` substring.
slow_skips=(
  fast_opt_dp::tests::frontier_dp_matches_global_checker
  dominance::tests::dominance_keeps_the_optimum_exhaustively
  dominance::tests::dominance_keeps_the_proven_optimum
  mirror_closure::box_mirrors_keep_phi_closed_exhaustively
  fast_opt_n3::class_cnf_keeps_known_optima
  proven_pruning::tests::proven_pruning_keeps_every_layout
  proven_pruning::tests::proven_pruning_keeps_merged_dust_layouts
  proven_pruning::tests::proven_pruning_keeps_the_optimum
)

locked() {
  if [ -n "${CPU_LOCK:-}" ]; then
    python3 - "$CPU_LOCK" "$@" <<'PY'
import fcntl, os, subprocess, sys
p = sys.argv[1]
fd = os.open(p, os.O_RDONLY) if os.path.isdir(p) else os.open(p, os.O_RDWR | os.O_CREAT, 0o644)
fcntl.flock(fd, fcntl.LOCK_EX)
sys.exit(subprocess.call(sys.argv[2:]))
PY
  else
    "$@"
  fi
}

t_start=$(date +%s)
step() { printf '\n== %s (+%ss)\n' "$1" "$(( $(date +%s) - t_start ))"; }

if [ "$lean" = 1 ]; then
  if [ ! -e formal/.lake ] && [ -n "${LAKE_SEED:-}" ] && [ -d "$LAKE_SEED/.lake" ]; then
    step "clone $LAKE_SEED/.lake"
    cp -cR "$LAKE_SEED/.lake" formal/.lake 2>/dev/null || cp -R "$LAKE_SEED/.lake" formal/.lake
  fi
  step "lake build"
  (cd formal && locked ~/.elan/bin/lake build 2>&1 | tail -n 3)
  # The default target does not refresh these executables. The exact tests
  # call them directly, so a cached binary can reject a newer certificate.
  step "build Lean search checkers"
  (cd formal && locked ~/.elan/bin/lake build search-check search-check-fast 2>&1 | tail -n 3)
  step "lake exe site-export"
  (cd formal && locked ~/.elan/bin/lake exe site-export 2>&1 | tail -n 1)
fi

rc=0
if [ "$cargo_on" = 1 ]; then
  args=(test --release --lib "$filter")
  test_args=()
  if [ "$mode" = quick ]; then
    for s in "${slow_skips[@]}"; do test_args+=(--skip "$s"); done
    echo "quick mode: skipping ${#slow_skips[@]} slow exhaustive checks (use --full for all)"
  fi
  test_args+=(${extra[@]+"${extra[@]}"})
  step "cargo ${args[*]} ($mode)"
  log=$(mktemp -t quick_check.XXXXXX)
  set +e
  locked cargo "${args[@]}" -- ${test_args[@]+"${test_args[@]}"} >"$log" 2>&1
  rc=$?
  set -e
  grep -E "^test .*(FAILED|panicked)|^failures:|test result|^error" "$log" || tail -n 30 "$log"
  [ "$rc" = 0 ] || echo "full log: $log"
  git checkout -- test/ 2>/dev/null || true
fi

step "done"
exit "$rc"
