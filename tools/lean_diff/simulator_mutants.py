"""Apply one simulator mutant in place, for the P4 mutation runs.

Usage (from the repository root):

    python3 tools/lean_diff/simulator_mutants.py m9
    LEAN_DIFF_DIR=/tmp/lean-diff-m9 cargo test --release --test lean_differential
    (cd formal && ~/.elan/bin/lake exe diff-check /tmp/lean-diff-m9 --examples 0)
    git checkout -- src/world/simulator.rs

Each mutant undoes one simulator fix (docs/lean_differential_p2_p4.md):

    m1      PR #69 problem 1: drop the external self hard-power source when
            solid power counts are recomputed.
    m8      PR #69 problem 8: dust normalization stops notifying consumers of
            recovered (OFF -> ON) dust.
    m9      PR #69 problem 9: solid power-count normalization notifies nobody.
    mfresh  the P1 fresh-start fix: stop re-evaluating torches that disagree
            with their support when normalization changed nothing.
"""

import pathlib
import sys

MUTANTS = {
    "m1": (
        "        let external = usize::from(self.hard_power_sources.contains(&(target, target)));",
        "        let external = 0;",
    ),
    "m8": (
        """            if (before_strength > 0) == is_on {
                continue;
            }""",
        """            if (before_strength > 0) == is_on || is_on {
                continue;
            }""",
    ),
    "m9": (
        "            for target in pos.forwards() {",
        "            for target in pos.forwards().into_iter().filter(|_| false) {",
    ),
    "mfresh": (
        "            if !normalized && !self.has_stale_torch() {",
        "            if !normalized {",
    ),
}


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in MUTANTS:
        sys.exit(f"usage: {sys.argv[0]} {{{','.join(MUTANTS)}}}")
    path = pathlib.Path("src/world/simulator.rs")
    source = path.read_text()
    old, new = MUTANTS[sys.argv[1]]
    if source.count(old) != 1:
        sys.exit(f"{sys.argv[1]}: the patched line is not unique in {path}; is it already mutated?")
    path.write_text(source.replace(old, new))
    print(f"applied {sys.argv[1]} to {path}")


if __name__ == "__main__":
    main()
