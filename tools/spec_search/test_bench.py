"""Exercise fail-closed comparisons against one fresh CLI result."""

import json
import tempfile
import unittest
from pathlib import Path

import bench
import migrate


class MigrationTests(unittest.TestCase):
    def test_legacy_booleans_and_aliases(self):
        self.assertEqual(migrate.translate(["S3_NOCHECK=0", "S2_THREADS=4"]),
                         {"tree": {"check": True, "threads": 4}})
        self.assertEqual(migrate.translate(["ANY_S4=1", "ANY_INST=xor2,mux"]),
                         {"anytime": {"comp": True, "reach": True, "instances": ["xor2", "mux"]}})
        for args in [["S3_NOCHECK=off"], ["ANY_TYPO=1"], ["ANYTIME_CHECK=/bin/true"],
                     ["S3_CASE=nand2", "S4_CASE=or2"]]:
            with self.assertRaises(ValueError):
                migrate.translate(args)


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        baseline = json.loads(bench.BASELINE.read_text())
        cls.case = next(c for c in baseline["cases"] if c["name"] == "half_adder")
        cls.budget = baseline
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        folder = Path(tmp.name) / "trial"
        cls.measured = bench.run_case(folder, cls.case, baseline)
        cls.directory = folder / "result"

    def test_limits_apply_per_case(self):
        self.assertFalse(self.measured["errors"])
        self.assertFalse(bench.regressions(dict(self.case, pins="any"),
                                           dict(self.case, lower=12, upper=14)))
        for change in (dict(lower=10), dict(upper=16), dict(pins="any")):
            self.assertTrue(bench.regressions(self.case, dict(self.case, **change)))

    def reject(self, filename, edited):
        file = self.directory / filename
        old = file.read_bytes()
        try:
            file.write_text(edited)
            with self.assertRaises(ValueError):
                bench.validate(self.directory, self.case, self.budget)
        finally:
            file.write_bytes(old)

    def test_mismatched_labels_masks_and_witness(self):
        for filename, path, value in [
            ("result.json", ["seeded"], True),
            ("result.json", ["settings", "tree", "lns"], True),
            ("result.json", ["nbt_transitions"], 15),
            ("result.json", ["outputs", 0, 0], "other"),
            ("layout.outputs.json", ["inputs", 0, "name"], "other"),
            ("layout.outputs.json", ["outputs", 0, "name"], "other"),
            ("certificate.json", ["outputs", 0], 0),
            ("certificate.json", ["witness", "cells", 0, 3], 0),
            ("certificate.json", ["witness", "pins"], "any"),
        ]:
            with self.subTest(file=filename, path=path):
                data = json.loads((self.directory / filename).read_text())
                parent = data
                for key in path[:-1]:
                    parent = parent[key]
                parent[path[-1]] = value
                self.reject(filename, json.dumps(data))

        cert = json.loads((self.directory / "certificate.json").read_text())
        cert["witness"]["sigma"].reverse()
        self.reject("certificate.json", json.dumps(cert))

    def test_checker_rejection_and_instance_drift(self):
        log = (self.directory / "checker.log").read_text()
        for before, after in [("U=", "U=rejected"), ("pins phi", "pins any"),
                              ("outputs=[8, 6]", "outputs=[6, 8]"), ("L=", "L=0\nL=")]:
            with self.subTest(before=before):
                self.assertIn(before, log)
                self.reject("checker.log", log.replace(before, after))


if __name__ == "__main__":
    unittest.main()
