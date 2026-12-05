#!/bin/sh
# Finish the last missing output from the measured 111-bit native placement.
set -eu
cd "$(dirname "$0")/../.."
out=${1:-$(mktemp -d)}
logic=test/alu_display/decoder_13_torch.nor
cargo build --release --example whole_decoder_exact
solver=target/release/examples/whole_decoder_exact

env WHOLE_RAW_PORT_WAVEFORMS=1 WHOLE_RAW_TRUTH_BITS=1 WHOLE_PROJECT_PORT_ROWS=1 \
    WHOLE_LOCAL_BRANCH=1 WHOLE_PORT_BITS=1 WHOLE_PREFER_LOGICAL_MS=10000 \
    WHOLE_LOGICAL_STAGE_MS=3000 WHOLE_CHECKPOINT_PHASES=1 WHOLE_LAZY_DUST_MERGE=1 \
    WHOLE_DIRECT_INPUT_INVERTERS=0 WHOLE_WARM_SIGNAL_PREFERENCE=1 WHOLE_STAGE_INPUT_CASES=1 \
    WHOLE_STAGE_REACHABILITY=1 WHOLE_OUTPUT_MODE=observable WHOLE_FLATTEN=1 \
    WHOLE_RANK_LEVELS=0 WHOLE_STAGE_LEVELS=0 WHOLE_SHARE_PAIR_TESTS=1 WHOLE_GROUPED_FEEDS=1 \
    WHOLE_EQUIVALENT_NETLIST="$logic" WHOLE_WARM_NETLIST="$logic" \
    WHOLE_WARM_PREDECESSOR=test/alu_display/decoder_native_111.rcell \
    WHOLE_WARM_PIN_CONTRACT=volume WHOLE_WARM_CARE_ROWS=ffff WHOLE_NATIVE_STAGE_ONLY=1 \
    WHOLE_WARM_RAW_BITS=1 WHOLE_WARM_GEOMETRY_DISTANCE=1 WHOLE_WARM_SOLID_TAPS=1 \
    WHOLE_WARM_PATH=fc04,fc8a,22,22000 WHOLE_WARM_PATH_EDIT=1 WHOLE_WARM_PATH_CONTACT=1 \
    WHOLE_WARM_PATH_WAVES=1 WHOLE_WARM_PATH_REOPEN=1 WHOLE_WARM_SOFT_END_ROOM=2 \
    WHOLE_WARM_SOFT_KEEP_OLD=1 WHOLE_WARM_ROOT_MS=95000 WHOLE_WARM_CORE_MS=10000 \
    WHOLE_WARM_ROUTE_SLACK=4 WHOLE_WARM_ROUTE_HOPS=3 WHOLE_WARM_NEW_BLOCKS=42 \
    WHOLE_WARM_EDITS=4 WHOLE_SEED=4 WHOLE_COFACTOR_DIM=16x17x9 WHOLE_COFACTOR_MS=280000 \
    "$solver" "$out" 16x17x9 30

"$solver" --check-nbt "$out/decoder.nbt" "$out/interface.json" >"$out/disk-verification.json"
python3 - "$out/disk-verification.json" <<'PY'
import json
import re
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
rtl = Path("test/alu_display/bcd_to_7seg.v").read_text()
digits = re.findall(r"digit == 4'd(\d+) \? 7'h([0-9a-f]+)", rtl)
assert [int(digit) for digit, _ in digits] == list(range(10))
expected = [int(mask, 16) for _, mask in digits] + [0] * 6
assert report["actual_segments"] == expected
assert report["distinct_output_sites"] == 7 and not report["aliased_outputs"]
assert report["static_correct_bits"] == 112 and report["ordered_transitions"] == 256
print(f"112/112 output bits, 256/256 transitions. {sys.argv[1]}")
PY
