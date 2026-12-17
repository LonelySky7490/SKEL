"""Run SKEL ablations sequentially, each in a fresh training process."""
import argparse
import csv
import datetime
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
DEFAULT_GROUPS = ("AT", "AH", "ATH", "AC")
METRICS = ("acc_pct", "seg_f1_pct", "event_f1_pct")
FIELDS = ("experiment", "status", "exit_code", "best_epoch", "best_avg_pct",
          *METRICS, "checkpoint", "log")


def group_name(text):
    name = text.upper()
    if name == "BASE" or name in DEFAULT_GROUPS:
        return name
    if not name or len(set(name)) != len(name) or set(name) - set("ABCD"):
        raise argparse.ArgumentTypeError("Use AT, AH, ATH, AC, BASE or a first-round ABCD combination")
    return "".join(sorted(name))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="*", type=group_name, default=list(DEFAULT_GROUPS),
                        help="default: AT AH ATH AC. T = temporal distance, H = two hardest seconds")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=54321)
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=1,
                        help="GPUs per experiment, selected via CUDA_VISIBLE_DEVICES")
    parser.add_argument("--batch-size", type=int, default=32, help="global training batch size")
    parser.add_argument("--data-dir", default=os.getenv("SKEL_DATA_DIR", "ovave_dataset_preprocessed"))
    original = Path("/home/liuchi/OV-AVEL/checkpoint/imagebind_huge.pth")
    default_weights = original if original.is_file() else Path(".checkpoints/imagebind_huge.pth")
    parser.add_argument("--weights", default=os.getenv("SKEL_IMAGEBIND", str(default_weights)))
    parser.add_argument("--output", default="ExpResults", help="parent for unique run directories")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print commands without writing or training")
    mode.add_argument("--check", action="store_true", help="check prerequisites only")
    args = parser.parse_args()
    if len(set(args.groups)) != len(args.groups):
        parser.error("Duplicate experiment in queue")
    if min(args.epochs, args.batch_size) < 1 or not 0 <= args.seed < 2**32:
        parser.error("epochs and batch-size must be positive, seed must be in [0, 2**32)")
    if args.batch_size % args.gpus:
        parser.error("--batch-size must be divisible by --gpus")
    return args


def launcher(gpus):
    cmd = [sys.executable, "-u"]
    if gpus > 1:
        # PyTorch 2.0.1 --standalone uses a fixed port and may advertise an
        # unresolvable host name. Keep both processes on loopback with a free port.
        cmd += ["-m", "torch.distributed.run", f"--nproc_per_node={gpus}",
                "--rdzv-backend=c10d", "--rdzv-endpoint=127.0.0.1:0", "--local-addr=127.0.0.1"]
    return cmd


def build_command(group, directory, args):
    flags = [] if group == "BASE" else ["--exp_" + letter.lower() for letter in group]
    return launcher(args.gpus) + [
        "train.py", "--lr", "2e-5", "--seed", str(args.seed),
        "--model", "fine_tune_baseline_v1_train_fully",
        "--snapshot_pref", str(directory) + os.sep,
        "--result_file", str(directory / "result.json"),
        "--n_epoch", str(args.epochs), "--train_batch_size", str(args.batch_size),
        "--val_batch_size", "32", "--test_batch_size", "32", "--val_data_type", "total",
        "--test_data_type", "total", "--test_strategy_type", "v1", "--eval_freq", "1",
        "--print_iter_freq", "100", "--clip_gradient", "0.8", "--num_clusters", "10",
        "--center_dropout", "0.7", "--manifold_token_num", "4",
    ] + flags


def check_environment(data, weights, env, gpus):
    missing = [str(data / split / mode) for split in ("train", "test")
               for mode in ("audio", "video") if not (data / split / mode).is_dir()]
    if not weights.is_file() or weights.stat().st_size == 0:
        missing.append(str(weights))
    if missing:
        raise SystemExit("Missing data or ImageBind weights:\n  " + "\n  ".join(missing)
                         + "\nUse --data-dir and --weights to specify the server paths.")
    # Import the actual training dependencies in a separate process before queuing work.
    subprocess.run([sys.executable, "train.py", "--help"], cwd=ROOT, env=env,
                   stdout=subprocess.DEVNULL, check=True)
    # Exercise a real NCCL collective before queuing hours of two-GPU work.
    subprocess.run(launcher(gpus) + ["-m", "utils.parallel", str(gpus)],
                   cwd=ROOT, env=env, check=True)


def read_metrics(directory):
    # Use the original train.py result as the authoritative score. The log supplies
    # the breakdown and the filename (early extra checkpoints are not always best).
    value = float(json.loads((directory / "result.json").read_text())["best_metric"])
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Invalid best_metric")
    result = {"best_avg_pct": f"{100 * value:.4f}"}
    latest = {}
    pending_path = False
    with (directory / "console.log").open(encoding="utf-8") as log:
        for line in log:
            if "Evaluation results (acc)" in line:
                parts = re.findall(r"\):\s*([0-9.]+)", line)
                latest = dict(zip(METRICS, [f"{float(x)*100:.2f}" for x in parts]))
            found = re.search(r"best average result at epoch-(\d+):", line)
            if found:
                result.update(latest, best_epoch=int(found.group(1)) + 1)
                pending_path = True
            if pending_path and line.startswith("best model is saved to "):
                result["checkpoint"] = Path(line.split("saved to ", 1)[1].strip()).name
                pending_path = False
    return result


def run_one(group, directory, cmd, env):
    directory.mkdir()
    log = directory / "console.log"
    row = dict(experiment=group, status="failed", log=str(log))
    with log.open("w", encoding="utf-8") as stream:
        code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL).returncode
    row["exit_code"] = code
    if code == 0:
        try:
            row.update(read_metrics(directory), status="done")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print(f"[{group}] Missing or invalid result: {exc}", flush=True)
    return row


def main():
    args = parse_args()
    data = Path(args.data_dir).expanduser().resolve()
    weights = Path(args.weights).expanduser().resolve()
    env = dict(os.environ, SKEL_DATA_DIR=str(data), SKEL_IMAGEBIND=str(weights))
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = Path(args.output).expanduser().resolve() / ("ABCD_" + stamp)
    commands = {g: build_command(g, output / g, args) for g in args.groups}
    print(f"Data: {data}\nWeights: {weights}\nQueue: {' -> '.join(args.groups)}")
    print(f"GPUs per experiment: {args.gpus}, global batch: {args.batch_size}, "
          f"per GPU: {args.batch_size // args.gpus}")
    if args.dry_run:
        for group, cmd in commands.items():
            print(f"[{group}] {shlex.join(cmd)}")
        return 0
    check_environment(data, weights, env, args.gpus)
    if args.check:
        print("Training imports, CUDA availability, input directories and weight path checked.")
        return 0
    output.mkdir(parents=True, exist_ok=False)
    plan = {"data": str(data), "weights": str(weights), "commands": commands,
            "gpus": args.gpus, "global_batch_size": args.batch_size,
            "per_gpu_batch_size": args.batch_size // args.gpus,
            "CUDA_VISIBLE_DEVICES": env.get("CUDA_VISIBLE_DEVICES")}
    (output / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"Results: {output}")
    failed = []
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as summary:
        writer = csv.DictWriter(summary, fieldnames=FIELDS)
        writer.writeheader()
        summary.flush()
        for i, (group, cmd) in enumerate(commands.items(), 1):
            print(f"[{i}/{len(commands)}] {group} -> {output / group / 'console.log'}", flush=True)
            row = run_one(group, output / group, cmd, env)
            writer.writerow(row)
            summary.flush()
            print(f"[{group}] {row['status']}  best Avg (%) = {row.get('best_avg_pct', '-')}", flush=True)
            if row["status"] != "done":
                failed.append(group)
    if failed:
        print("Failed groups: " + " ".join(failed) + ". See each console.log.", file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
