"""The real TensorCompiler.compile_and_execute, run up to and including the kernel build, with no GPU and no CUDA toolkit.

Each case runs in a child process in a temporary directory: pycuda is replaced by a mock (importing tensorlang.compiler
creates a CUDA context otherwise), and a fake `nvcc` on PATH builds an empty shared library with gcc, or fails when the
generated source contains the word NVCC_FAIL (a tensor of that name puts it there). The run stops at the first kernel
launch, because the empty library has no kernels; what these tests check is what is on disk by then:

  * the cache directory of a program is the same for its relative and absolute paths, and is never the program file
  * a program outside the working directory gets a directory of its own under cache/__external__/
  * a failed nvcc leaves the previous kernel.cu and kernel.so as they were and keeps the failing source

    python3 -m unittest discover -s tests/python -v
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

FAKE_NVCC = """#!/bin/sh
out=""; prev=""; src=""
for a in "$@"; do
  if [ "$prev" = "-o" ]; then out="$a"; fi
  prev="$a"; src="$a"
done
if grep -q NVCC_FAIL "$src" 2>/dev/null; then echo "$src: error: fake nvcc failure" >&2; exit 1; fi
echo "$*" >> "$FAKE_NVCC_LOG"
echo 'int tl_stub;' | gcc -shared -fPIC -x c - -o "$out"
"""

DRIVER = """
import sys
from unittest import mock
for name in ("pycuda", "pycuda.autoinit", "pycuda.driver"):
    sys.modules[name] = mock.MagicMock()
sys.path.insert(0, sys.argv[1])
from tensorlang.compiler import TensorCompiler
try:
    TensorCompiler().compile_and_execute(sys.argv[2])
except SystemExit:
    pass
"""

GOOD = "let x: Tensor[f32, (2, 2)] = [[1.0, 2.0], [3.0, 4.0]]\nlet y = add(x, x)\ny\n"
BAD = "let x: Tensor[f32, (2, 2)] = [[1.0, 2.0], [3.0, 4.0]]\nlet NVCC_FAIL = add(x, x)\nNVCC_FAIL\n"


def toolchain_missing():
    if shutil.which("gcc") is None or shutil.which("sh") is None or os.name != "posix":
        return "needs sh and gcc on a POSIX system"
    try:
        import lark, numpy, pandas  # noqa: F401, E401
    except ImportError as exc:
        return f"needs {exc.name}"
    return None


@unittest.skipIf(toolchain_missing(), toolchain_missing() or "")
class StubbedCompileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.work = self.tmp / "work"
        (self.work / "tests").mkdir(parents=True)
        os.symlink(ROOT / "tensorlang.lark", self.work / "tensorlang.lark")      # the compiler reads it from the cwd
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        (self.bin / "nvcc").write_text(FAKE_NVCC)
        (self.bin / "nvcc").chmod(0o755)
        self.log = self.tmp / "nvcc.log"
        self.log.write_text("")

    def write(self, name, text, base=None):
        path = (base or self.work) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def compile(self, program):
        env = dict(os.environ, PATH=f"{self.bin}{os.pathsep}{os.environ['PATH']}", FAKE_NVCC_LOG=str(self.log))
        for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
            env.pop(k, None)
        proc = subprocess.run([sys.executable, "-c", DRIVER, str(ROOT), str(program)], cwd=self.work, env=env,
                              capture_output=True, text=True, timeout=120)
        return proc.stdout + proc.stderr

    def builds(self):
        return len(self.log.read_text().splitlines())

    def files(self, relative):
        d = self.work / "cache" / relative
        return sorted(p.name for p in d.iterdir()) if d.is_dir() else None

    def test_a_relative_path_builds_into_cache_under_its_own_name(self):
        self.write("tests/p.tl", GOOD)
        self.compile("tests/p.tl")
        self.assertEqual(self.files("tests/p.tl"), ["kernel.cu", "kernel.so"])
        self.assertEqual(self.builds(), 1)

    def test_an_absolute_path_works_and_shares_the_directory_of_the_relative_one(self):
        program = self.write("tests/p.tl", GOOD)
        self.compile("tests/p.tl")
        out = self.compile(program.resolve())                                       # before v0.5.11: FileExistsError
        self.assertNotIn("FileExistsError", out)
        self.assertEqual(self.builds(), 1, "the absolute form must reuse the kernel the relative form built")
        self.assertEqual(self.files("tests/p.tl"), ["kernel.cu", "kernel.so"])

    def test_an_absolute_path_on_the_first_run_builds_normally_and_leaves_the_program_alone(self):
        program = self.write("tests/p.tl", GOOD)
        out = self.compile(program.resolve())
        self.assertNotIn("FileExistsError", out)
        self.assertTrue(program.is_file())
        self.assertEqual(program.read_text(), GOOD)
        self.assertEqual(self.files("tests/p.tl"), ["kernel.cu", "kernel.so"])

    def test_a_program_outside_the_working_directory_gets_its_own_directory_under_external(self):
        program = self.write("p.tl", GOOD, base=self.tmp / "elsewhere")
        out = self.compile(program.resolve())
        self.assertNotIn("FileExistsError", out)
        self.assertEqual(program.read_text(), GOOD)
        external = (self.work / "cache" / "__external__" / program.resolve().relative_to("/")).as_posix()
        self.assertEqual(sorted(p.name for p in Path(external).iterdir()), ["kernel.cu", "kernel.so"])

    def test_a_dotdot_path_reuses_the_directory_of_the_plain_one(self):
        self.write("tests/p.tl", GOOD)
        self.compile("tests/p.tl")
        self.compile("tests/../tests/p.tl")
        self.assertEqual(self.builds(), 1)

    def test_a_failed_first_build_leaves_only_the_failing_source_and_says_where(self):
        self.write("tests/p.tl", BAD)
        out = self.compile("tests/p.tl")
        self.assertEqual(self.files("tests/p.tl"), ["kernel.failed.cu"])
        self.assertIn("kernel.failed.cu", out)
        self.assertIn("NVCC_FAIL", (self.work / "cache/tests/p.tl/kernel.failed.cu").read_text())

    def test_a_failed_rebuild_keeps_the_previous_kernel_untouched(self):
        self.write("tests/p.tl", GOOD)
        self.compile("tests/p.tl")
        d = self.work / "cache/tests/p.tl"
        cu_before, so_before = (d / "kernel.cu").read_bytes(), (d / "kernel.so").read_bytes()
        self.write("tests/p.tl", BAD)
        self.compile("tests/p.tl")
        self.assertEqual((d / "kernel.cu").read_bytes(), cu_before)
        self.assertEqual((d / "kernel.so").read_bytes(), so_before)
        self.assertEqual(self.files("tests/p.tl"), ["kernel.cu", "kernel.failed.cu", "kernel.so"])

    def test_a_later_success_removes_the_failed_source(self):
        self.write("tests/p.tl", BAD)
        self.compile("tests/p.tl")
        self.write("tests/p.tl", GOOD)
        self.compile("tests/p.tl")
        self.assertEqual(self.files("tests/p.tl"), ["kernel.cu", "kernel.so"])

    def test_an_unchanged_program_is_not_recompiled(self):
        self.write("tests/p.tl", GOOD)
        self.compile("tests/p.tl")
        self.compile("tests/p.tl")
        self.assertEqual(self.builds(), 1)


if __name__ == "__main__":
    unittest.main()
