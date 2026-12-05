"""Build the project's pinned CaDiCaL and run the release whole-box experiment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path, help="new output directory")
parser.add_argument("--pad-y", type=int, default=0, help="extra rows beyond the existing pins")
args = parser.parse_args()
if args.pad_y < 0:
    parser.error("padding must be non-negative")

root = Path(__file__).resolve().parents[2]

def capture(command):
    return subprocess.check_output(command, cwd=root, text=True)

events = capture(["cargo", "build", "--release", "--example", "whole_decoder_voxels",
                  "--message-format=json-render-diagnostics"])

# Only resolve packages for this host. Optional packages for other targets
# might not have been downloaded when a release build can already run offline.
host = next(line.split(": ", 1)[1] for line in capture(["rustc", "-vV"]).splitlines()
            if line.startswith("host: "))
metadata = json.loads(capture(["cargo", "metadata", "--offline", "--filter-platform", host,
                               "--format-version", "1"]))
cadical, = (p for p in metadata["packages"] if p["name"] == "cadical")
headers = Path(cadical["manifest_path"]).parent / "cadical" / "src"
archive, = (Path(e["out_dir"]) / "libccadical.a" for e in map(json.loads, events.splitlines())
            if e["reason"] == "build-script-executed" and e["package_id"] == cadical["id"])
example = Path(metadata["target_directory"]) / "release" / "examples" / "whole_decoder_voxels"
# Concurrent experiments must not replace a running native helper.
with tempfile.TemporaryDirectory(prefix="redstone-voxel-sat-") as tmp:
    helper = Path(tmp) / "voxel_decisions"
    subprocess.run([os.environ.get("CXX", "c++"), "-O2", "-std=c++17", "-I", str(headers),
                    "tools/alu_display/voxel_decisions.cpp", str(archive), "-o", str(helper)],
                   cwd=root, check=True)
    subprocess.run([str(example), str(args.directory.resolve()), str(args.pad_y)], cwd=root,
                   env={**os.environ, "VOXEL_DECISIONS": str(helper)}, check=True)
