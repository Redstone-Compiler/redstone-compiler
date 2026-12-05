#!/bin/bash
# Run the fast_opt_xor harness under the shared CPU lock.
# Usage: NOTES=<notes dir> tools/fast_opt_xor/locked.sh <log> <test> [KEY=VALUE ...] [-- <test> KEY=VALUE ...]
# Each "--"-separated group is one run of `<test>` with its environment.
set -u
cd "$(dirname "$0")/../.."
log="$1"; shift
bin=$(ls -t target/release/deps/redstone_compiler-* | grep -v '\.d$' | head -1)
until mkdir "$NOTES/cpu.lock" 2>/dev/null; do sleep 20; done
trap 'rmdir "$NOTES/cpu.lock"' EXIT
echo "LOCK $(date '+%F %T') $(uptime)" >> "$log"
while [ $# -gt 0 ]; do
  test="$1"; shift
  vars=()
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do vars+=("$1"); shift; done
  [ $# -gt 0 ] && shift
  echo "RUN $(date '+%T') $test ${vars[*]} | $(uptime | sed 's/.*averages: //')" >> "$log"
  env "${vars[@]}" "$bin" "$test" --exact --ignored --nocapture 2>/dev/null | grep -E '^XOR_' >> "$log"
done
echo "UNLOCK $(date '+%F %T') $(uptime)" >> "$log"
