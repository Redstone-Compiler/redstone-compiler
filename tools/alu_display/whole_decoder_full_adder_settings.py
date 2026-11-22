#!/usr/bin/env python3
"""Run the ordinary decoder constructor with the full-adder search settings.

No NOR scaffolds, port rails, flattened/duplicated logic, or initial placement.
Decoder endpoint policy remains anywhere-observable (not adder-specific pins).
Usage: python3 tools/alu_display/whole_decoder_full_adder_settings.py FRESH_DIR
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def main():
    dest = Path(sys.argv[1]).resolve()
    dest.mkdir(parents=True, exist_ok=False)
    subprocess.run(["cargo", "build", "--release", "--example", "whole_decoder_construct"],
                   cwd=ROOT, check=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("CONSTRUCT_")}
    settings = {
        "WIDTH": 2, "HEIGHT": 10, "WINDOW": 2, "MAX_WINDOW": 4,
        "OVERLAP": 1, "MAX_OVERLAP": 1, "BACKTRACKS": 0,
        "ORDER": "smallest-cone", "STEP_SECONDS": 60, "STEP_OPT_MS": 5000,
        "BUDGET_SECONDS": 600, "RESTARTS": 7, "WORKERS": 8,
        "GIVEN_SIGNALS": 1, "OUTPUT_MODE": "anywhere",
        "COMPACT_SECONDS": 1800, "COMPACT_STEP_SECONDS": 20,
        "COMPACT_MINIMIZE": 1, "REPAIR_OPT_MS": 5000, "SELECT_COMPACTED": 1,
    }
    env.update({"CONSTRUCT_" + k: str(v) for k, v in settings.items()})
    command = [str(ROOT / "target/release/examples/whole_decoder_construct"), str(dest / "attempt")]
    launch = {"settings": settings, "command": command, "start_unix": time.time(),
              "wall_timeout_seconds": 6900,
              "timing_policy": "Same as historical compact full-adder: no delay constraint; record output delays.",
              "interface_policy": "Decoder retains anywhere-observable outputs; no adder-specific a/b/s pin constraints."}
    (dest / "launch.json").write_text(json.dumps(launch, indent=2) + "\n")
    print("START: ordinary full-adder construction settings, 60s/window, up to 8 attempts; then up to 1800s compaction", flush=True)
    started = time.monotonic()
    with (dest / "run.log").open("w") as log:
        try:
            process = subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                     stderr=subprocess.STDOUT, timeout=6900)
            result = {"exit_code": process.returncode, "wall_timeout": False}
        except subprocess.TimeoutExpired:
            result = {"exit_code": None, "wall_timeout": True}
    result["wall_seconds"] = time.monotonic() - started
    (dest / "process.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    report_path = dest / "attempt/attempt.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        print(json.dumps({k: report.get(k) for k in ["status", "construct_ms", "compact_ms", "constructed", "compacted", "error"]}), flush=True)


if __name__ == "__main__":
    main()
