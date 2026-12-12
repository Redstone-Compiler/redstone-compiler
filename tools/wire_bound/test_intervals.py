"""Fast regression tests for checker output and the Rust/Lean interface."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
import intervals
import mount
import nbt
import run
import shared
from spec_at import code, index


class FixtureChecks(unittest.TestCase):
    def test_clean_replay_and_tampering(self):
        src = intervals.FIXTURES / "adder2-583.nbt"
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "shared" / src.name
            changes = shared.repair(src, dst, True)
            self.assertEqual(shared.check_pairs(src, dst, changes, 4), 2)
            for path in (dst, dst.with_suffix(".interface.json")):
                original = path.read_bytes()
                path.write_bytes(original + b"!")
                with self.assertRaisesRegex(SystemExit, "DRIFT"):
                    shared.repair(src, dst, True)
                path.write_bytes(original)

    def test_conflicting_namespace(self):
        strict, _ = run.run(1)
        row = strict[0]
        pins = dict(row["lean"], lev=row["lean"]["lev"][::-1])
        with self.assertRaisesRegex(ValueError, "conflicting pin geometries"):
            run.lean_file([row], [dict(row, lean=pins)])


class CheckerReply(unittest.TestCase):
    def test_only_complete_checks_certify(self):
        hist = [12, 3] + [0] * 15
        header = f"hist={json.dumps(hist, separators=(',', ':'))} wire=2 blocks=3"
        good = f"{header}\nsample=64 hint_ns=21 row_ns=4\nworkers=3 check_us=6 total_us=15\nPASS cases=64"

        def parse(reply, rc=0):
            return intervals.verdict(reply, rc, hist, 2, 64, 3)

        self.assertIsNone(parse(good))
        self.assertEqual(parse(header + "\nREJECT support-lever count=2", 1), "support-lever count=2")
        self.assertEqual(parse("REJECT pin mismatch", 1), "pin mismatch")
        for old, new in (("PASS cases=64", "PART 0/3 domain=64"), ("cases=64", "cases=63"),
                         ("wire=2", "wire=3"), ("12,3", "11,3"), ("blocks=3", "blocks=4"),
                         ("workers=3", "workers=4"), ("sample=64", "REJECT pins\nsample=64")):
            with self.subTest(old=old), self.assertRaises(RuntimeError):
                parse(good.replace(old, new))
        with self.assertRaises(RuntimeError):
            parse(good, 1)


class MountChecks(unittest.TestCase):
    def test_directions(self):
        # Expected NBT facing -> compiler support, Lean wall offset and repeater input.
        # The repeater's input faces away from a same-facing wall block's support.
        for facing, direction, offset, repeater in (
            ("north", (1, 0, 0), 0, 9), ("south", (-1, 0, 0), 1, 8),
            ("east", (0, -1, 0), 2, 11), ("west", (0, 1, 0), 3, 10),
        ):
            with self.subTest(facing=facing), tempfile.TemporaryDirectory() as tmp:
                palette = [dict(Name="minecraft:" + name, Properties=dict(facing=facing, face="wall"))
                           for name in ("lever", "redstone_wall_torch", "repeater")]
                blocks = [dict(state=i, pos=[2, 1, i]) for i in range(3)]
                raw = dict(size=[3, 3, 3], blocks=blocks, palette=palette)
                path = Path(tmp) / "directions.nbt"
                path.write_bytes(b"\x0a\x00\x00" + mount.encode(raw)[1])
                world = nbt.load(path)
                self.assertEqual(world[0, 2, 1], ("switch", direction))
                self.assertEqual(world[1, 2, 1], ("torch", direction))
                self.assertEqual(world[2, 2, 1], ("repeater", (0, 0, -1)))
                self.assertEqual([code(p) for p in palette], [13 + offset, 4 + offset, repeater])

    def test_switch_gap(self):
        layout = dict(size=[4, 4, 3], kinds=[0] * 48)
        lever, solid, gate = (0, 1, 1), (1, 1, 1), (2, 1, 1)
        world = {lever: ("switch", (0, 0, -1)), solid: ("solid", None),
                 gate: ("torch", (-1, 0, 0)), (1, 1, 2): ("dust", (0, 0, -1))}
        changes = [dict(new=solid, added=True)]

        def risk():
            result = intervals.mount_diagnostics(world, layout, changes)
            self.assertEqual(bool(result["switch_gap"]), result["rust_lean_divergence_risk"])
            return result["switch_gap"]

        self.assertEqual(risk(), [dict(lever=lever, solid=solid, reader=gate, kind="torch")])
        self.assertEqual(changes[0]["adjacent_dust"], [(1, 1, 2)])
        self.assertEqual(changes[0]["readers"], [gate])
        world[gate] = ("repeater", (0, 0, -1))
        i = index(layout["size"], gate)
        layout["kinds"][i] = 9
        self.assertEqual(risk()[0]["kind"], "repeater")
        layout["kinds"][i] = 8
        self.assertFalse(risk())
        layout["kinds"][i] = 9
        world[lever] = ("switch", (1, 0, 0))
        self.assertFalse(risk())


if __name__ == "__main__":
    unittest.main()
