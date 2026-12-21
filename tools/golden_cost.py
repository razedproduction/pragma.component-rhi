#!/usr/bin/env python3
"""Matched wgpu and native cost runs for the V3 golden scenes (DECISIONS.md #46, #47).

Runs the ignored `golden_cost::matched` test in release:
  - `--runs` times with PRAGMA_COST_PROVIDER=both, which also asserts byte equality of every
    readback, for the timing and heap columns;
  - once each with `wgpu` and `native` alone, so the process memory a run prints belongs to one
    provider (each run is its own process).
Prints a Markdown table: for every column the middle of the per-run medians, then the process
memory of the single-provider runs. Column meanings are documented in the test's header.

With --lavapipe, the Vulkan loader is pointed at target/lvp/lvp_icd.x86_64.json through
VK_ICD_FILENAMES (a native path) and target/lvp is prepended to PATH; VK_DRIVER_FILES alone
did not switch the driver on Windows.

Usage:
  python tools/golden_cost.py [--lavapipe] [--runs 3] [--out FILE]
"""

import argparse
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# libtest prints "test matched ... " before the first captured line.
LINE = re.compile(r"(?:^|\s)(cost|process) (\w+=.*)$")
PAIR = re.compile(r'(\w+)=("[^"]*"|\S+)')


def run(provider, env):
    cmd = [
        "cargo", "test", "--release", "-p", "pragma_rhi", "--all-features",
        "--test", "golden_cost", "--", "--ignored", "--exact", "matched",
        "--nocapture", "--test-threads=1",
    ]
    env = dict(env, PRAGMA_COST_PROVIDER=provider)
    out = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    if out.returncode != 0:
        sys.stderr.write(out.stdout + out.stderr)
        raise SystemExit(f"golden_cost failed for {provider}")
    rows = []
    for line in out.stdout.splitlines():
        match = LINE.search(line.strip())
        if match:
            fields = {k: v.strip('"') for k, v in PAIR.findall(match.group(2))}
            rows.append((match.group(1), fields))
    return rows


def middle(values):
    return statistics.median_low(values)


def collect(rows_by_run, provider):
    table = {}
    for rows in rows_by_run:
        for kind, fields in rows:
            if kind == "cost" and fields["provider"] == provider:
                key = (fields["adapter"], fields["scene"])
                table.setdefault(key, []).append(fields)
    return table


def us(values):
    return f"{middle([int(v) for v in values]) / 1000:.1f}" if values else "–"


def mid(values):
    return str(middle([int(v) for v in values])) if values else "–"


def mib(value):
    return value if value == "n/a" else f"{int(value) / 2**20:.1f} MiB"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lavapipe", action="store_true")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out")
    args = parser.parse_args()

    env = dict(os.environ)
    if args.lavapipe:
        lvp = ROOT / "target" / "lvp"
        env["VK_ICD_FILENAMES"] = str(lvp / "lvp_icd.x86_64.json")
        env["PATH"] = str(lvp) + os.pathsep + env.get("PATH", "")

    runs = [run("both", env) for _ in range(args.runs)]
    alone = {p: run(p, env) for p in ("wgpu", "native")}
    wgpu = collect(runs, "wgpu")
    native = collect(runs, "native")

    lines = [
        "| Adapter | Scene | wgpu submit | validate | record | queue | native queue "
        "| wgpu GPU pass | native GPU pass | native GPU all | bytes |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, w in wgpu.items():
        n = native.get(key, [])
        hashes = {f["hash"] for f in w + n}
        lines.append(
            f"| {key[0]} | {key[1]} | {us([f['submit'] for f in w])} "
            f"| {us([f['validate'] for f in w])} | {us([f['record'] for f in w])} "
            f"| {us([f['queue'] for f in w])} | {us([f['queue'] for f in n])} "
            f"| {us([f['gpu_pass'] for f in w])} | {us([f['gpu_pass'] for f in n])} "
            f"| {us([f['gpu_all'] for f in n])} | {'equal' if len(hashes) == 1 else 'DIFFER'} |"
        )
    lines += [
        "",
        "| Adapter | Scene | wgpu allocs / peak B | native allocs / peak B "
        "| wgpu device B | wgpu reserved B | wgpu scene B | native scene B |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, w in wgpu.items():
        n = native.get(key, [])
        lines.append(
            f"| {key[0]} | {key[1]} "
            f"| {mid([f['allocs'] for f in w])} / {mid([f['peak'] for f in w])} "
            f"| {mid([f['allocs'] for f in n])} / {mid([f['peak'] for f in n])} "
            f"| {mid([f['device'] for f in w])} | {mid([f['reserved'] for f in w])} "
            f"| {mid([f['scene_device'] for f in w])} | {mid([f['scene_device'] for f in n])} |"
        )
    lines += [
        "",
        "| Process | start WS | start private | peak WS | peak private | end WS | end private |",
        "|---|---|---|---|---|---|---|",
    ]
    for provider, rows in [("both", runs[0])] + list(alone.items()):
        for kind, f in rows:
            if kind == "process":
                lines.append(
                    f"| {provider} | {mib(f['start_resident'])} | {mib(f['start_private'])} "
                    f"| {mib(f['peak_resident'])} | {mib(f['peak_private'])} "
                    f"| {mib(f['end_resident'])} | {mib(f['end_private'])} |"
                )
    single = {
        p: {(f["adapter"], f["scene"]): f["hash"] for k, f in rows if k == "cost"}
        for p, rows in alone.items()
    }
    agree = single["wgpu"] == single["native"] and all(
        single["wgpu"].get(key) == w[0]["hash"] for key, w in wgpu.items()
    )
    lines += ["", f"Single-provider hashes agree with the matched runs: {agree}"]
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    if not agree:
        raise SystemExit("hashes differ")


if __name__ == "__main__":
    main()
