#!/usr/bin/env python3
"""CPU against native compute costs for the V5c study (crates/pragma_rhi/tests/compute_cost.rs).

Runs the ignored `compute_cost::measure` test in release, `--runs` times in each mode (cpu,
gpu, frame), every run a process of its own, and prints Markdown tables: each cell is the
middle of the per-run medians with their lowest and highest in brackets. Column meanings are
documented in the test's header. Times are milliseconds.

With --lavapipe, the Vulkan loader is pointed at target/lvp/lvp_icd.x86_64.json through
VK_ICD_FILENAMES (a native path) and target/lvp is prepended to PATH, as in golden_cost.py.
lavapipe is a software driver: its numbers are not GPU evidence.

Usage:
  python tools/compute_cost.py [--lavapipe] [--runs 3] [--out FILE]
"""

import argparse
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAIR = re.compile(r"(\w+)=(\S+)")
TABLES = [
    ("cpu", ["cpu1", "cpun"]),
    ("gpu", ["upload", "submit", "wait", "readback", "total", "gpu"]),
    ("frame", ["draw", "gpu", "cpu", "render_draw", "render_gpu", "render_cpu"]),
]


def run(mode, env):
    cmd = [
        "cargo", "test", "--release", "-p", "pragma_rhi", "--no-default-features",
        "--features", "native", "--test", "compute_cost", "--", "--ignored", "--exact",
        "measure", "--nocapture", "--test-threads=1",
    ]
    env = dict(env, PRAGMA_COST_MODE=mode)
    out = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    if out.returncode != 0:
        sys.stderr.write(out.stdout + out.stderr)
        raise SystemExit(f"compute_cost failed in mode {mode}")
    rows, about, transient = {}, [], []
    for line in out.stdout.splitlines():
        # libtest prints "test measure ... " before the first captured line.
        line = line.removeprefix("test measure ... ").strip()
        if line.startswith(("adapter ", "timestamps ")):
            about.append(line)
        elif line.startswith("transient "):
            transient.append(line)
        elif line.startswith("cost "):
            fields = dict(PAIR.findall(line))
            rows[(fields["work"], int(fields["words"]))] = fields
    if not rows:
        sys.stderr.write(out.stdout + out.stderr)
        raise SystemExit(f"compute_cost printed nothing in mode {mode}")
    return rows, about, transient


def cell(values):
    if any(v == "unsupported" for v in values):
        return "unsupported"
    numbers = [float(v) for v in values]
    return f"{statistics.median(numbers):.4g} [{min(numbers):.4g}, {max(numbers):.4g}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lavapipe", action="store_true")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out")
    args = parser.parse_args()
    env = dict(os.environ)
    if args.lavapipe:
        lvp = ROOT / "target" / "lvp"
        env["VK_ICD_FILENAMES"] = str(lvp / "lvp_icd.x86_64.json")
        env["PATH"] = str(lvp) + os.pathsep + env["PATH"]
    modes = [mode for mode, _ in TABLES if not (args.lavapipe and mode == "cpu")]
    results = {mode: [] for mode in modes}
    about, transient = [], []
    # Modes alternate between runs, so slow drift of the machine reaches all of them.
    for i in range(args.runs):
        for mode in modes:
            rows, lines, flips = run(mode, env)
            transient += [f"run {i + 1}: {line}" for line in flips]
            results[mode].append(rows)
            about = about or lines
            print(f"run {i + 1}/{args.runs} {mode} done", file=sys.stderr)
    text = [*about, f"runs={args.runs}", f"transient one-bit readbacks={len(transient)}"]
    text += [*transient, ""]
    for mode, columns in TABLES:
        if mode not in results:
            continue
        text += [f"### {mode}", "", "| work | words | " + " | ".join(columns) + " |"]
        text.append("|---" * (len(columns) + 2) + "|")
        for key in results[mode][0]:
            cells = [cell([r[key][c] for r in results[mode]]) for c in columns]
            text.append(f"| {key[0]} | 2^{key[1].bit_length() - 1} | " + " | ".join(cells) + " |")
        text.append("")
    report = "\n".join(text)
    print(report)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
