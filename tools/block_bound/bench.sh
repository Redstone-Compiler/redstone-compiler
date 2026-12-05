#!/bin/sh
# Track T2 A/B of ExactTuning::static_block_bound under the shared CPU lock.
# Usage: NOTES=<shared notes folder> OUT=<dir> tools/block_bound/bench.sh
set -u
NOTES=${NOTES:?}
OUT=${OUT:-target/block_bound}
mkdir -p "$OUT"
cargo build --release --tests >/dev/null 2>&1
until mkdir "$NOTES/cpu.lock" 2>/dev/null; do sleep 20; done
trap 'rmdir "$NOTES/cpu.lock"' EXIT
run() {
  tag=$1; shift
  echo "$tag start $(date '+%F %T') load: $(uptime | sed 's/.*averages: //')" >> "$OUT/log.txt"
  env "$@" cargo test --release --lib fast_opt_lower_bound_bench -- --ignored --nocapture 2>/dev/null \
    | grep '^{' >> "$OUT/$tag.jsonl"
  echo "$tag end $(date '+%F %T') load: $(uptime | sed 's/.*averages: //')" >> "$OUT/log.txt"
}
run a_default ONLY=not,nor2,nor2_big,or2,and2,nand2 SEEDS=1,2,3 WORKER_SET=1,8 SECONDS=60
run a_merge MERGE=1 ONLY=and2,nand2 SEEDS=1,2,3 WORKER_SET=1,8 SECONDS=60
run b_xor ONLY=xor2 SEEDS=1 WORKER_SET=8,1 SECONDS=120
run b_xor_merge MERGE=1 ONLY=xor2 SEEDS=1 WORKER_SET=8 SECONDS=120
