"""Compare SAT time and independently verified geometry under nested coordinate bounds."""
import itertools
import json
import random
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=False)
jobs = list(itertools.product([1, 2, 3, 4, 5], [(10, 16), (16, 16), (24, 16), (24, 24)]))
random.Random(17).shuffle(jobs)
results = []
for seed, (lanes, rows) in jobs:
    attempt = out / f'{lanes}x{rows}-seed{seed}'
    command = [root/'target/release/examples/whole_decoder_coordinates', attempt,
               str(lanes), str(rows), str(seed), '5']
    run = subprocess.run(command, capture_output=True, text=True)
    report = json.loads((attempt/'report.json').read_text())
    report.pop('net_placement', None)
    if run.returncode:
        report.update(status='physical-or-run-error', error=run.stderr)
    results.append(report)
    (out/'summary.json').write_text(json.dumps(results, indent=2)+'\n')
    print(attempt.name, report['status'], round(report['solve_seconds'], 3), flush=True)
