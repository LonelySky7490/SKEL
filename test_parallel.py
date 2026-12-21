"""Run the real queue with lightweight subprocesses. No CUDA or data required."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import run_experiments as runner


# Each fake trainer sees exactly one device. Synchronize with files so the test
# fails if the two jobs run serially or a slot is assigned before its job exits.
TRAINER = """
import os, sys, time
from pathlib import Path

if '--help' in sys.argv:
    sys.exit(0)
def arg(flag):
    return sys.argv[sys.argv.index(flag) + 1]
result = Path(arg('--result_file'))
group = result.parent.name
root = result.parent.parent
gpu = os.environ['CUDA_VISIBLE_DEVICES']
assert ',' not in gpu
assert arg('--seed') == '54321' and arg('--train_batch_size') == '32'
assert arg('--n_epoch') == '5' and arg('--lr') == '2e-5'
extras = {'ATVN': [], 'ATVNE': ['--exp_edge'], 'ATVNS': ['--exp_student'], 'ATVNP': ['--exp_path']}
assert [s for s in sys.argv if s.startswith('--exp_')] == ['--exp_a', '--exp_t', '--exp_v', '--exp_n'] + extras[group]
assert Path(arg('--snapshot_pref')) == result.parent
print(group, gpu)
busy = root / ('busy_' + gpu)
busy.touch(exist_ok=False)
try:
    (root / group / 'started').touch(exist_ok=False)
    if os.environ.get('OVERLAP_TEST'):
        wait_for = {'ATVN': 'ATVNS', 'ATVNE': 'ATVN', 'ATVNS': 'ATVNP'}.get(group)
        deadline = time.monotonic() + 8
        while wait_for and not (root / wait_for / 'started').exists():
            assert time.monotonic() < deadline, 'jobs did not overlap'
            time.sleep(0.02)
        if group == 'ATVNE' and os.environ.get('FAIL_ATVNE'):
            sys.exit(17)
    result.write_text('{"best_metric": 0.51}')
finally:
    busy.unlink()
"""


class IndependentJobs(unittest.TestCase):
    def test_selection(self):
        self.assertEqual(runner.select_devices(None, 2), ["0", "1"])
        self.assertEqual(runner.select_devices("4,2", 1), ["4"])
        self.assertEqual(runner.select_devices("GPU-a, GPU-b, GPU-c", 2), ["GPU-a", "GPU-b"])
        for bad in ("", "-1", "3", "0,0", "3,-1"):
            with self.assertRaises(SystemExit):
                runner.select_devices(bad, 2)

    def test_parallel_jobs_refill_slots_after_success_or_failure(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                self.run_jobs(2, fail)

    def test_single_gpu_serial(self):
        self.run_jobs(1, False)

    def run_jobs(self, count, fail):
        with tempfile.TemporaryDirectory(prefix="skel test ") as tmp:
            root = Path(tmp)
            for name in ("run_abcd.sh", "run_experiments.py"):
                shutil.copyfile(runner.ROOT / name, root / name)
            (root / "train.py").write_text(TRAINER)
            # Exercise preflight from the shell entry point without requiring GPUs.
            (root / "torch.py").write_text("""
import os
class cuda:
    is_available = staticmethod(lambda: True)
    device_count = staticmethod(lambda: len(os.environ['CUDA_VISIBLE_DEVICES'].split(',')))
    get_device_name = staticmethod(lambda i: 'test')
def empty(n, device):
    assert device in ('cuda:0', 'cuda:1')
""")
            for split in ("train", "test"):
                for mode in ("audio", "video"):
                    (root / split / mode).mkdir(parents=True)
            weights = root / "weights"
            weights.write_bytes(b"sample")
            env = dict(os.environ, PYTHON=sys.executable, CUDA_VISIBLE_DEVICES="3,5",
                       SKEL_DATA_DIR=tmp, SKEL_IMAGEBIND=str(weights),
                       OVERLAP_TEST="yes" if count == 2 else "", FAIL_ATVNE="yes" if fail else "")
            cmd = ["bash", str(root / "run_abcd.sh"), *runner.ROUND_FOUR]
            if count == 2:
                cmd += ["--gpus", "2"]
            result = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=25)
            self.assertEqual(result.returncode, int(fail), result.stdout + result.stderr)
            output, = (root / "ExpResults").glob("ABCD_*")
            plan = json.loads((output / "plan.json").read_text())
            expected = {"ATVN": "3", "ATVNE": "5", "ATVNS": "5", "ATVNP": "3"}
            if count == 1:
                expected = dict.fromkeys(expected, "3")
            self.assertEqual(plan["gpu_by_experiment"], expected)
            self.assertEqual(plan["batch_size_per_experiment"], 32)
            with (output / "summary.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 4)
            if count == 1:
                self.assertEqual([r["experiment"] for r in rows], list(expected))
            self.assertEqual({r["experiment"]: r["gpu"] for r in rows}, expected)
            for row in rows:
                name = row["experiment"]
                failed = fail and name == "ATVNE"
                self.assertEqual(row["exit_code"], "17" if failed else "0")
                self.assertEqual(row["status"], "failed" if failed else "done")
                self.assertEqual(Path(row["log"]).read_text().strip(), f"{name} {expected[name]}")
                self.assertEqual(plan["commands"][name][1:3], ["-u", "train.py"])


if __name__ == "__main__":
    unittest.main()
