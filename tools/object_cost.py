#!/usr/bin/env python3
"""Object benchmark of the native provider against wgpu (crates/pragma_rhi/tests/object_cost.rs).

Builds the ignored `object_cost::measure` test in release and runs it `--runs` times, every run
a process of its own that measures both providers in turn. With --base, a second checkout that
has the same benchmark is built too and the two alternate, so a clock that drifts reaches both:
that is how two commits are compared.

Cells are the median of the runs' medians, in brackets the lowest first and the highest third
quartile of any run. Ratios are taken inside one run (or, against --base, between the runs of
one round) and shown as median [lowest, highest]. Columns are explained in the test's header.
Times are milliseconds.

With --lavapipe, the Vulkan loader is pointed at target/lvp/lvp_icd.x86_64.json through
VK_ICD_FILENAMES (a native path) and target/lvp is prepended to PATH, as in golden_cost.py.
lavapipe is a software driver: its numbers are not GPU evidence.

Usage:
  python tools/object_cost.py [--base CHECKOUT] [--lavapipe] [--runs 3] [--rounds 3] [--out FILE]
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAIR = re.compile(r"(\w+)=(\S+)")
COLUMNS = ["write", "record", "submit", "validate", "execute", "wait", "frame", "gpu"]
RATIOS = ["record", "submit", "execute", "frame", "gpu"]


def build(root):
    """The test executable of a checkout."""
    cmd = [
        "cargo", "test", "--release", "-p", "pragma_rhi", "--all-features",
        "--test", "object_cost", "--no-run", "--message-format=json",
    ]
    out = subprocess.run(cmd, cwd=root, stdout=subprocess.PIPE, text=True)
    if out.returncode != 0:
        raise SystemExit(f"the benchmark does not build in {root}")
    for line in out.stdout.splitlines():
        message = json.loads(line) if line.startswith("{") else {}
        if message.get("executable") and message.get("target", {}).get("name") == "object_cost":
            return message["executable"]
    raise SystemExit(f"cargo named no object_cost executable in {root}")


def run(executable, env):
    cmd = [executable, "--ignored", "--exact", "measure", "--nocapture", "--test-threads=1"]
    out = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    if out.returncode != 0:
        sys.stderr.write(out.stdout + out.stderr)
        raise SystemExit("object_cost failed")
    rows, about = {}, []
    for line in out.stdout.splitlines():
        # libtest prints "test measure ... " before the first line.
        line = line.removeprefix("test measure ... ").strip()
        if line.startswith(("adapter ", "timestamps ", "picture ", "memory ")):
            about.append(line)
        elif line.startswith("cost "):
            f = dict(PAIR.findall(line))
            cells = {
                c: None if f[c] == "unsupported" else [float(v) for v in f[c].split(":")]
                for c in COLUMNS
            }
            rows[(int(f["objects"]), f["variant"], f["provider"])] = cells
    if not rows:
        raise SystemExit("object_cost printed nothing")
    return rows, about


def cell(values):
    if any(v is None for v in values):
        return "unsupported"
    mid, low, high = zip(*values)
    return f"{statistics.median(mid):.3g} [{min(low):.3g}, {max(high):.3g}]"


def ratio(pairs):
    if any(a is None or b is None or b[0] == 0 for a, b in pairs):
        return "-"
    values = [a[0] / b[0] for a, b in pairs]
    return f"{statistics.median(values):.3g} [{min(values):.3g}, {max(values):.3g}]"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|---" * len(head) + "|",
            *("| " + " | ".join(row) + " |" for row in rows), ""]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--lavapipe", action="store_true")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--out")
    args = parser.parse_args()
    env = dict(os.environ, PRAGMA_OBJECT_ROUNDS=str(args.rounds))
    if args.lavapipe:
        lvp = ROOT / "target" / "lvp"
        env["VK_ICD_FILENAMES"] = str(lvp / "lvp_icd.x86_64.json")
        env["PATH"] = str(lvp) + os.pathsep + env["PATH"]
    executables = {"head": build(ROOT)}
    if args.base:
        executables = {"base": build(args.base.resolve()), **executables}
    results = {name: [] for name in executables}
    about = {}
    for i in range(args.runs):
        # The order turns around in every round.
        for name in list(executables)[:: 1 if i % 2 == 0 else -1]:
            rows, lines = run(executables[name], env)
            results[name].append(rows)
            about[name] = lines
            print(f"run {i + 1}/{args.runs} {name} done", file=sys.stderr)
    text = [f"runs={args.runs} rounds={args.rounds}", ""]
    for name, lines in about.items():
        text += [f"{name}:", "", "```text", *lines, "```", ""]
    keys = sorted(results["head"][0], key=lambda k: (k[0],))
    for name, runs in results.items():
        text += [f"### {name}, ms", ""] + table(
            ["objects", "variant", "provider", *COLUMNS],
            [[str(k[0]), k[1], k[2], *(cell([r[k][c] for r in runs]) for c in COLUMNS)]
             for k in keys])
        if any(k[2] == "wgpu" for k in keys) and any(k[2] == "native" for k in keys):
            text += [f"### {name}, native over wgpu", ""] + table(
                ["objects", "variant", *RATIOS],
                [[str(k[0]), k[1],
                  *(ratio([(r[k][c], r[(k[0], k[1], "wgpu")][c]) for r in runs])
                    for c in RATIOS)]
                 for k in keys if k[2] == "native"])
    if args.base:
        text += ["### head over base", ""] + table(
            ["objects", "variant", "provider", *RATIOS],
            [[str(k[0]), k[1], k[2],
              *(ratio([(h[k][c], b[k][c]) for h, b in zip(results["head"], results["base"])])
                for c in RATIOS)]
             for k in keys])
    report = "\n".join(text)
    print(report)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
