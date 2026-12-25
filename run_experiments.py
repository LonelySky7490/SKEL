"""Run independent SKEL experiments, one single-GPU process per available slot."""
import argparse
from collections import deque
import csv
import datetime
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
ROUND_THREE = {
    "ATC10": ("--exp_c", "--full_fg_weight", "0.10"),
    "ATLR": ("--exp_lr",),
    "ATV": ("--exp_v",),
    "ATX": ("--exp_x",),
}
ROUND_FOUR = {
    "ATVN": (),
    "ATVNE": ("--exp_edge",),
    "ATVNS": ("--exp_student",),
    "ATVNP": ("--exp_path",),
}
ROUND_FIVE = {
    "ATDIV": "--exp_encoded_div",
    "ATFG": "--exp_fg_clusters",
    "ATCL": "--exp_student_cl",
    "ATMASK": "--exp_teacher_mask",
}
ROUND_SIX = {
    "AT": (),
    "AT-S4": ("--train_ce_scale", "4"),
    "AT-BG": ("--pure_bg_weight", "0.75"),
    "AT-S4-BG": ("--train_ce_scale", "4", "--pure_bg_weight", "0.75"),
}
ROUND_SEVEN = {
    "R7A": ("--train_ce_scale", "6", "--pure_bg_weight", "0.75"),
    "R7B": (*ROUND_SIX["AT-S4-BG"], "--run_kd_weight", "0.05"),
    "R7C": (*ROUND_SIX["AT-S4-BG"], "--run_attn_weight", "0.01"),
    "R7D": (*ROUND_SIX["AT-S4-BG"], "--run_kd_weight", "0.05", "--run_attn_weight", "0.01"),
}
ROUND_EIGHT = ("R8B", "R8D", "R8C", "R8A", "R8E")
ROUND_NINE = ("R9D", "R9A", "R9B", "R9C", "R9G", "R9H", "R9J", "R9E", "R9I", "R9F")
RETEST_GROUPS = ROUND_NINE + ROUND_EIGHT
DEFAULT_GROUPS = ROUND_NINE
ROUND_TWO = ("AT", "AH", "ATH", "AC")
METRICS = ("acc_pct", "seg_f1_pct", "event_f1_pct")
FIELDS = ("experiment", "status", "exit_code", "best_epoch", "best_avg_pct",
          *METRICS, "checkpoint", "log", "gpu")


def group_name(text):
    name = text.upper()
    if name == "BASE" or any(name in groups for groups in
                              (ROUND_NINE, ROUND_EIGHT, ROUND_SEVEN, ROUND_SIX, ROUND_FIVE, ROUND_FOUR, ROUND_THREE, ROUND_TWO)):
        return name
    if not name or len(set(name)) != len(name) or set(name) - set("ABCD"):
        raise argparse.ArgumentTypeError(
            "Use R9A through R9J, R8B, R8D, R8C, R8A, R8E, R7A, R7B, R7C, R7D, AT, AT-S4, AT-BG, AT-S4-BG, ATDIV, ATFG, ATCL, ATMASK, "
            "ATVN, ATVNE, ATVNS, ATVNP, ATC10, ATLR, ATV, ATX, AH, ATH, AC, "
            "BASE or a first-round ABCD combination")
    return "".join(sorted(name))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="*", type=group_name, default=list(DEFAULT_GROUPS),
                        help="default: " + " ".join(DEFAULT_GROUPS) + ". Previous groups still work explicitly.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=54321)
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=1,
                        help="maximum simultaneous experiments, each on its own GPU")
    parser.add_argument("--batch-size", type=int, default=32, help="batch size per experiment")
    parser.add_argument("--data-dir", default=os.getenv("SKEL_DATA_DIR", "ovave_dataset_preprocessed"))
    original = Path("/home/liuchi/OV-AVEL/checkpoint/imagebind_huge.pth")
    default_weights = original if original.is_file() else Path(".checkpoints/imagebind_huge.pth")
    parser.add_argument("--weights", default=os.getenv("SKEL_IMAGEBIND", str(default_weights)))
    parser.add_argument("--output", default="ExpResults", help="parent for unique run directories")
    parser.add_argument("--evaluate", type=Path, metavar="RUN_OR_CHECKPOINT",
                        help="evaluate a single round-eight or round-nine group using its run directory or checkpoint")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print commands without writing or training")
    mode.add_argument("--check", action="store_true", help="check prerequisites only")
    args = parser.parse_args()
    if len(set(args.groups)) != len(args.groups):
        parser.error("Duplicate experiment in queue")
    if args.evaluate and (len(args.groups) != 1 or args.groups[0] not in RETEST_GROUPS):
        parser.error("--evaluate needs exactly one group from " + ", ".join(RETEST_GROUPS))
    if min(args.epochs, args.batch_size) < 1 or not 0 <= args.seed < 2**32:
        parser.error("epochs and batch-size must be positive, seed must be in [0, 2**32)")
    return args


def select_devices(visible, count):
    """Preserve the scheduler's CUDA device IDs and ordering, including UUIDs."""
    if visible is None:
        return [str(i) for i in range(count)]
    devices = [item.strip() for item in visible.split(",")][:count]
    if len(devices) < count or any(item in ("", "-1") for item in devices):
        raise SystemExit(f"Need {count} visible GPU(s). Check CUDA_VISIBLE_DEVICES={visible!r}.")
    if len(set(devices)) != count:
        raise SystemExit("CUDA_VISIBLE_DEVICES must name distinct GPUs.")
    return devices


def evaluation_checkpoint(group, source):
    path = source.expanduser().resolve()
    if path.is_dir():
        with (path / "summary.csv").open(encoding="utf-8") as stream:
            matches = [r for r in csv.DictReader(stream)
                       if r["experiment"] == group and r["status"] == "done" and r["checkpoint"]]
        if len(matches) != 1:
            raise ValueError(f"No unique completed {group} checkpoint in {path}/summary.csv")
        path = path / group / Path(matches[0]["checkpoint"]).name
    if not path.is_file():
        raise FileNotFoundError(path)
    if not re.search(rf"_{group}_epoch[0-9]+\.pth\.tar$", path.name):
        raise ValueError(f"Expected a {group} checkpoint with its original group and epoch suffix")
    return path


def build_command(group, directory, args):
    if group in ROUND_NINE:
        flags = ["--exp_a", "--exp_t", *ROUND_SIX["AT-S4-BG"], "--round9", group]
    elif group in ROUND_EIGHT:
        flags = ["--exp_a", "--exp_t", *ROUND_SIX["AT-S4-BG"], "--round8", group]
    elif group in ROUND_SEVEN:
        flags = ["--exp_a", "--exp_t", *ROUND_SEVEN[group]]
    elif group in ROUND_SIX:
        flags = ["--exp_a", "--exp_t", *ROUND_SIX[group]]
    elif group in ROUND_FIVE:
        flags = ["--exp_a", "--exp_t", ROUND_FIVE[group]]
    elif group in ROUND_FOUR:
        flags = ["--exp_a", "--exp_t", "--exp_v", "--exp_n", *ROUND_FOUR[group]]
    elif group in ROUND_THREE:
        flags = ["--exp_a", "--exp_t", *ROUND_THREE[group]]
    else:
        flags = [] if group == "BASE" else ["--exp_" + letter.lower() for letter in group]
    checkpoint = getattr(args, "evaluate", None)
    if checkpoint:
        checkpoint = evaluation_checkpoint(group, checkpoint)
        directory = checkpoint.parent
    output_args = (["--evaluate", "--resume", str(checkpoint)] if checkpoint else
                   ["--result_file", str(directory / "result.json")])
    return [
        sys.executable, "-u", "train.py", "--lr", "2e-5", "--seed", str(args.seed),
        "--model", "fine_tune_baseline_v1_train_fully",
        "--snapshot_pref", str(directory) + os.sep,
        *output_args,
        "--n_epoch", str(args.epochs), "--train_batch_size", str(args.batch_size),
        "--val_batch_size", "32", "--test_batch_size", "32", "--val_data_type", "total",
        "--test_data_type", "total", "--test_strategy_type", "v1", "--eval_freq", "1",
        "--print_iter_freq", "100", "--clip_gradient", "0.8", "--num_clusters", "10",
        "--center_dropout", "0.7", "--manifold_token_num", "4",
    ] + flags


def check_environment(data, weights, env, devices):
    missing = [str(data / split / mode) for split in ("train", "test")
               for mode in ("audio", "video") if not (data / split / mode).is_dir()]
    if not weights.is_file() or weights.stat().st_size == 0:
        missing.append(str(weights))
    if missing:
        raise SystemExit("Missing data or ImageBind weights:\n  " + "\n  ".join(missing)
                         + "\nUse --data-dir and --weights to specify the server paths.")
    # Import the actual training dependencies in a separate process before queuing work.
    selected = dict(env, CUDA_VISIBLE_DEVICES=",".join(devices))
    subprocess.run([sys.executable, "train.py", "--help"], cwd=ROOT, env=selected,
                   stdout=subprocess.DEVNULL, check=True)
    probe = """
import os, sys, torch
devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
available = torch.cuda.device_count() if torch.cuda.is_available() else 0
if available != len(devices):
    sys.exit(f'Expected {len(devices)} usable GPU(s), found {available}. Check CUDA_VISIBLE_DEVICES.')
for i, device in enumerate(devices):
    torch.empty(1, device=f'cuda:{i}')
    print(f'GPU {device}: {torch.cuda.get_device_name(i)}')
"""
    subprocess.run([sys.executable, "-c", probe], cwd=ROOT, env=selected, check=True)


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


def result_row(group, directory, gpu, code):
    row = dict(experiment=group, status="failed", gpu=gpu, exit_code=code,
               log=str(directory / "console.log"))
    if code == 0:
        try:
            row.update(read_metrics(directory), status="done")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print(f"[{group}] Missing or invalid result: {exc}", flush=True)
    return row


def save_plan(output, plan):
    path = output / "plan.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_queue(output, plan, env, summary):
    """Only the parent assigns free GPUs and writes the shared summary."""
    pending = deque(plan["commands"])
    running = {}
    failed = []
    writer = csv.DictWriter(summary, fieldnames=FIELDS)
    writer.writeheader()
    summary.flush()
    try:
        while pending or running:
            for gpu in plan["devices"]:
                if gpu in running:
                    group, child = running[gpu]
                    code = child.poll()
                    if code is None:
                        continue
                    del running[gpu]
                    row = result_row(group, output / group, gpu, code)
                    writer.writerow(row)
                    summary.flush()
                    print(f"[GPU {gpu}] {group} {row['status']}  "
                          f"best Avg (%) = {row.get('best_avg_pct', '-')}", flush=True)
                    if row["status"] != "done":
                        failed.append(group)
                if not pending:
                    continue
                group = pending.popleft()
                directory = output / group
                directory.mkdir()
                log = directory / "console.log"
                # Each child sees its assigned device as cuda:0, even for IDs like 3,5.
                child_env = dict(env, CUDA_VISIBLE_DEVICES=gpu)
                with log.open("w", encoding="utf-8") as stream:
                    child = subprocess.Popen(plan["commands"][group], cwd=ROOT, env=child_env,
                                             stdout=stream, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL)
                running[gpu] = (group, child)
                plan["gpu_by_experiment"][group] = gpu
                save_plan(output, plan)
                print(f"[GPU {gpu}] {group} pid={child.pid} -> {log}", flush=True)
            if running:
                time.sleep(0.2)
    finally:
        # Stopping the queue should not leave independent trainers occupying GPUs.
        for _, child in running.values():
            child.terminate()
        for _, child in running.values():
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    return failed


def main():
    args = parse_args()
    data = Path(args.data_dir).expanduser().resolve()
    weights = Path(args.weights).expanduser().resolve()
    env = dict(os.environ, SKEL_DATA_DIR=str(data), SKEL_IMAGEBIND=str(weights))
    devices = select_devices(env.get("CUDA_VISIBLE_DEVICES"), min(args.gpus, len(args.groups)))
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = Path(args.output).expanduser().resolve() / ("ABCD_" + stamp)
    try:
        commands = {g: build_command(g, output / g, args) for g in args.groups}
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Cannot resolve evaluation checkpoint: {exc}") from exc
    print(f"Data: {data}\nWeights: {weights}\nQueue: {' -> '.join(args.groups)}")
    print(f"Independent GPU slots: {', '.join(devices)}. Batch per experiment: {args.batch_size}.")
    if "ATLR" in args.groups and args.epochs <= 3:
        print("ATLR only changes the learning rate from epoch 4. This run is equivalent to AT.")
    if args.epochs == 1 and set(args.groups).intersection(("ATFG", "ATCL", "ATMASK")):
        print("ATFG, ATCL and ATMASK need epoch 2 for the center bank to affect training.")
    if args.epochs == 1 and set(args.groups).intersection(("R7B", "R7D")):
        print("Run distillation starts at epoch 2. At epoch 1 R7B matches AT-S4-BG and R7D matches R7C.")
    if not args.evaluate and any(g in ROUND_NINE for g in args.groups):
        print("Independent starts from ImageBind. New losses start at epoch 2. "
              "R9D averages from epoch 3, first changes predictions at epoch 4.")
    if not args.evaluate and any(g in ROUND_EIGHT for g in args.groups):
        print("Independent training from ImageBind. R8A/B/C/D start at epoch 2, R8E at epoch 4.")
    if args.dry_run:
        for i, (group, cmd) in enumerate(commands.items()):
            slot = (f"GPU {devices[i % len(devices)]}" if i < len(devices) or len(devices) == 1
                    else "next free GPU")
            print(f"[{group}, {slot}] {shlex.join(cmd)}")
        return 0
    check_environment(data, weights, env, devices)
    if args.check:
        print("Training imports, CUDA availability, input directories and weight path checked.")
        return 0
    if args.evaluate:
        return subprocess.run(commands[args.groups[0]], cwd=ROOT,
                              env=dict(env, CUDA_VISIBLE_DEVICES=devices[0])).returncode
    output.mkdir(parents=True, exist_ok=False)
    plan = {"data": str(data), "weights": str(weights), "commands": commands,
            "gpus": args.gpus, "devices": devices, "gpu_by_experiment": {},
            "batch_size_per_experiment": args.batch_size,
            "CUDA_VISIBLE_DEVICES": env.get("CUDA_VISIBLE_DEVICES")}
    save_plan(output, plan)
    print(f"Results: {output}")
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as summary:
        failed = run_queue(output, plan, env, summary)
    if failed:
        print("Failed groups: " + " ".join(failed) + ". See each console.log.", file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda sig, frame: sys.exit(128 + sig))
    sys.exit(main())
