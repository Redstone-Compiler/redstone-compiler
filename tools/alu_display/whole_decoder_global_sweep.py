#!/usr/bin/env python3
"""Bounded whole-model experiments. No templates, fixed cells, or windows.

Build first: cargo build --release --example whole_decoder_exact
Usage: python3 tools/alu_display/whole_decoder_global_sweep.py FRESH_DIR [SECONDS]
Every attempt runs in its own process; UNKNOWN is never treated as infeasible.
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
    seconds = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    assert seconds > 0
    dest.mkdir(parents=True, exist_ok=False)
    # Compare power justification, space, then timing with explicit identical
    # output contracts. Different rank/vocabulary bounds remain different models.
    cases = [
        ("base", "8x12x6", 8, 0, False, 1),
        ("case-ranks", "8x12x6", 8, 8, False, 1),
        ("larger", "12x16x6", 8, 8, False, 1),
        ("larger-relaxed-delay", "12x16x6", 12, 8, False, 1),
        ("logical-torches", "8x12x6", 8, 0, True, 2),
    ]
    results = []
    for name, dim, delay, case_rank, logical_torches, multiplier in cases:
        limit = seconds * multiplier
        directory = dest / name
        env = {k: v for k, v in os.environ.items() if not k.startswith("WHOLE_")}
        env.update(WHOLE_WORKERS="4", WHOLE_OPTIMIZE="1", WHOLE_DELAY=str(delay),
                   WHOLE_CANONICAL="1", WHOLE_SYMMETRY="1", WHOLE_FLATTEN="1",
                   WHOLE_CASE_RANK=str(case_rank), WHOLE_PIN_CONTRACT="free",
                   WHOLE_LOGICAL_TORCHES=str(int(logical_torches)))
        command = [str(ROOT / "target/release/examples/whole_decoder_exact"),
                   str(directory), dim, str(limit)]
        start = time.monotonic()
        print(f"START {name}: {dim}, D={delay}, case_rank={case_rank}", flush=True)
        with (dest / f"{name}.log").open("w") as log:
            try:
                process = subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                         stderr=subprocess.STDOUT, timeout=limit + 120)
                exit_code = process.returncode
                status = "finished" if exit_code == 0 else "process-failed"
            except subprocess.TimeoutExpired:
                exit_code = None
                status = "wall-timeout"
        report_path = directory / "attempt.json"
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        result = dict(name=name, process_status=status, exit_code=exit_code,
                      wall_seconds=time.monotonic() - start, attempt=report)
        results.append(result)
        (dest / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps({"name": name, "process": status,
                          **{k: report.get(k) for k in ("status", "variables", "clauses", "encode_ms", "solve_ms", "blocks", "output_delays", "improvements")}}), flush=True)


if __name__ == "__main__":
    main()
