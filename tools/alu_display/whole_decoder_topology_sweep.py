#!/usr/bin/env python3
"""Bounded, sequential whole-model topology experiments; never build a fallback."""
import hashlib
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--merged-only', action='store_true')
    parser.add_argument('--larger-only', action='store_true')
    parser.add_argument('--workers', type=int, help='override per-attempt worker counts')
    args = parser.parse_args()
    if args.workers is not None and args.workers < 1:
        parser.error('--workers must be positive')
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    plans = [
        ('direct-8x10x6', 'direct', '8x10x6', 120, 0, 24, 4),
        ('merged-8x10x6', 'merged', '8x10x6', 180, 8, 24, 4),
        ('merged-10x12x6', 'merged', '10x12x6', 300, 12, 32, 1),
    ]
    if args.merged_only:
        plans = [p for p in plans if p[1] == 'merged']
    if args.larger_only:
        plans = plans[-1:]
    results = []
    for name, mode, dimensions, seconds, case_rank, trace_rank, planned_workers in plans:
        env = {k: v for k, v in os.environ.items() if not k.startswith('WHOLE_')}
        settings = dict(WHOLE_CONNECTIVITY=mode, WHOLE_FLATTEN='1',
                        WHOLE_OPTIMIZE='0', WHOLE_WORKERS=str(args.workers or planned_workers), WHOLE_SEED='1',
                        WHOLE_DELAY='0', WHOLE_STAGE_LEVELS='24',
                        WHOLE_RANK_LEVELS='24', WHOLE_CASE_RANK=str(case_rank),
                        WHOLE_TOPOLOGY_RANK=str(trace_rank), WHOLE_CANONICAL='1',
                        WHOLE_SYMMETRY='0', WHOLE_PIN_CONTRACT='free',
                        WHOLE_OUTPUT_MODE='observable')
        env.update(settings)
        (directory / f'{name}.env.json').write_text(json.dumps(settings, indent=2)+'\n')
        started = time.monotonic()
        print(f'START {name} solver={seconds}s', flush=True)
        wall_timeout = False
        with (directory / f'{name}.log').open('w') as log:
            try:
                result = subprocess.run(
                    [str(ROOT/'target/release/examples/whole_decoder_exact'),
                     str(directory/name), dimensions, str(seconds)],
                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                    timeout=seconds+180, check=False)
                exit_code = result.returncode
            except subprocess.TimeoutExpired:
                wall_timeout, exit_code = True, None
        report_path = directory/name/'attempt.json'
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        keys = ('status','dim','connectivity','output_mode','nor_gates','fixed_cells',
                'removable_cells','given_signals','variables','clauses','encode_ms',
                'solve_ms','refinements','cost','output_delays','repeaters','torches',
                'verification','last_rejection','topology_rank_levels')
        entry = {k: report[k] for k in keys if k in report}
        entry.update(name=name, settings=settings, exit_code=exit_code,
                     wall_timeout=wall_timeout, process_seconds=time.monotonic()-started)
        if wall_timeout:
            entry['status'] = 'wall-timeout'
        elif exit_code != 0:
            entry['status'] = 'process-error'
        model = directory/name/'whole-topology.rsdsl'
        if model.exists():
            entry['model_sha256'] = hashlib.sha256(model.read_bytes()).hexdigest()
        results.append(entry)
        (directory/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
        print(json.dumps(entry), flush=True)
        if report.get('status') == 'verified':
            break
    return 0 if any(r.get('status') == 'verified' for r in results) else 2

if __name__ == '__main__':
    raise SystemExit(main())
