"""The collector's "core" preset names every tracked module of the package, so an uploaded code.txt can be imported."""
import importlib.util
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("collector", ROOT / "tools" / "collector.py")
collector = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(collector)


class CorePresetTests(unittest.TestCase):
    def test_every_tracked_module_is_in_core(self):
        try:
            out = subprocess.run(["git", "ls-files", "tensorlang"], cwd=ROOT, capture_output=True, text=True, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            self.skipTest(f"git is not usable here: {exc}")
        modules = {f for f in out.stdout.split() if f.endswith(".py")}
        if not modules:
            self.skipTest("no tracked files (not a git checkout)")
        self.assertEqual(sorted(modules - set(collector.PRESETS["core"])), [])


if __name__ == "__main__":
    unittest.main()
