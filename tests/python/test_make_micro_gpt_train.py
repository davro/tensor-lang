"""tools/make_micro_gpt_train.py must not write into tests/ unless it is told to (v0.5.11).

Until then its default output was the committed probe test and its weight fixtures, so any run without --out-tl and
--weights replaced a test; a gradient-check run once did exactly that.

    python3 -m unittest discover -s tests/python -v
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import make_micro_gpt_train as gen  # noqa: E402


class GeneratorOutputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cwd = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, self.cwd)
        self.dir = Path(tmp.name)

    def run_main(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                gen.main(list(argv))
            except SystemExit as exc:
                return exc.code, out.getvalue()
        return None, out.getvalue()

    def files(self):
        return sorted(str(p.relative_to(self.dir)) for p in self.dir.rglob("*") if p.is_file())

    def test_the_defaults_are_not_the_committed_probe(self):
        self.assertNotEqual(gen.SCRATCH_TL, gen.PROBE_TL)
        self.assertNotEqual(gen.SCRATCH_WEIGHTS, gen.PROBE_WEIGHTS)
        self.assertTrue(gen.SCRATCH_TL.startswith("build/") and gen.SCRATCH_WEIGHTS.startswith("build/"))

    def test_a_plain_run_writes_under_build_and_nothing_under_tests(self):
        self.run_main()
        files = self.files()
        self.assertIn(gen.SCRATCH_TL, files)
        self.assertTrue(files)
        self.assertTrue(all(f.startswith("build/") for f in files), files)
        self.assertFalse((self.dir / "tests").exists())

    def test_a_perf_run_without_output_flags_does_not_touch_tests_either(self):
        self.run_main("--perf", "--steps", "1")
        self.assertFalse((self.dir / "tests").exists())
        self.assertTrue((self.dir / gen.SCRATCH_TL).is_file())

    def test_check_writes_nothing(self):
        code, _ = self.run_main("--check")
        self.assertEqual(code, 0)
        self.assertEqual(self.files(), [])

    def test_update_probe_writes_the_committed_locations(self):
        self.run_main("--update-probe")
        files = self.files()
        self.assertIn(gen.PROBE_TL, files)
        self.assertIn(f"{gen.PROBE_WEIGHTS}/wte.npy", files)
        self.assertIn(f"{gen.PROBE_WEIGHTS}/config.json", files)
        self.assertFalse((self.dir / "build").exists())

    def test_the_program_loads_the_weights_it_was_written_with(self):
        self.run_main()
        text = (self.dir / gen.SCRATCH_TL).read_text()
        self.assertIn(f'load("{gen.SCRATCH_WEIGHTS}/wte.npy")', text)
        self.assertNotIn("tests/fixtures", text)
        self.run_main("--update-probe")
        self.assertIn(f'load("{gen.PROBE_WEIGHTS}/wte.npy")', (self.dir / gen.PROBE_TL).read_text())

    def test_explicit_flags_win_over_both_defaults(self):
        self.run_main("--update-probe", "--out-tl", "elsewhere/p.tl", "--weights", "elsewhere/w")
        files = self.files()
        self.assertIn("elsewhere/p.tl", files)
        self.assertIn("elsewhere/w/wte.npy", files)
        self.assertFalse((self.dir / "tests").exists())

    def test_the_weight_config_keeps_the_keys_it_always_had(self):
        import json
        self.run_main("--update-probe")
        config = json.loads((self.dir / gen.PROBE_WEIGHTS / "config.json").read_text())
        self.assertNotIn("update_probe", config)
        for key in ("layers", "dim", "seq", "vocab", "ff_mult", "steps", "lr", "seed", "init_std", "out_tl", "weights"):
            self.assertIn(key, config)

    def test_two_runs_give_identical_files(self):
        self.run_main()
        first = {f: (self.dir / f).read_bytes() for f in self.files()}
        self.run_main()
        self.assertEqual(first, {f: (self.dir / f).read_bytes() for f in self.files()})


if __name__ == "__main__":
    unittest.main()
