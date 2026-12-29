#!/usr/bin/env python3
"""Times the switches of `crates/pragma_rhi_vk/src/speed.rs` over scenes of the renderer.

    python tools/speed.py --renderer ../pragma.component-renderer [--scene relief ...] [SWITCH ...]

Builds the renderer's `frame_budget` against this checkout with `--cfg pragma_speed`, in a target
directory of its own, and puts the renderer's Cargo.lock back. Then runs each scene without a
switch and with each one, forwards and then backwards, and prints the medians of both runs, the
change against the mean of the plain runs, and whether the last picture is the same. Without
names all switches but the idle ones are run; `a+b` runs two at once. What follows `--` goes to the program.
"""

import argparse
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
GIT = "https://github.com/razedproduction/pragma.component-rhi"
# They leave the renderer's shaders as they are after optimization, so they run only by name.
IDLE = {"no-index-clamp", "no-shift-mask", "no-division-test", "no-depth-clamp"}
WANTED = ("GPU passes", "of it record", "frame to frame")


def switches():
    text = (ROOT / "crates/pragma_rhi_vk/src/speed.rs").read_text(encoding="utf-8")
    return re.findall(r'^    "([a-z0-9-]+)",$', text, re.M)


def build(renderer):
    path = (ROOT / "crates/pragma_rhi").as_posix()
    lock = renderer / "Cargo.lock"
    before = lock.read_bytes()
    env = dict(os.environ)
    env["RUSTFLAGS"] = f"{env.get('RUSTFLAGS', '')} --cfg pragma_speed".strip()
    target = ROOT / "target/speed-renderer"
    command = ["cargo", "build", "--release", "-p", "pragma_renderer", "--example", "frame_budget",
               "--target-dir", str(target), "--config", f'patch."{GIT}".pragma_rhi.path="{path}"']
    try:
        subprocess.run(command, cwd=renderer, env=env, check=True)
    finally:
        lock.write_bytes(before)
    return target / "release/examples" / ("frame_budget.exe" if os.name == "nt" else "frame_budget")


def run(program, scene, switch, size, extra, out):
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.rgba8"):
        old.unlink()
    env = dict(os.environ, PRAGMA_SPEED=switch.replace("+", ","))
    command = [str(program), "--adapter", "any", "--scene", scene, "--size", size, "--out", str(out)]
    done = subprocess.run(command + extra, env=env, capture_output=True, text=True, errors="replace")
    if done.returncode:
        print(done.stdout[-2000:], done.stderr[-2000:], sep="\n", file=sys.stderr)
        return None, None
    times = {}
    for name in WANTED:
        found = re.search(re.escape(name) + r"\s+median\s+([\d.]+) ms", done.stdout)
        times[name] = float(found[1]) if found else float("nan")
    picture = b"".join(p.read_bytes() for p in sorted(out.glob("*.rgba8")))
    return times, picture


def difference(a, b):
    if not a or not b:
        return "no picture"
    if a == b:
        return "same"
    if len(a) != len(b):
        return "another size"
    steps = [abs(x - y) for x, y in zip(a, b) if x != y]
    return f"{len(steps)} bytes, at most {max(steps)}"


def main():
    options = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    options.add_argument("--renderer", type=pathlib.Path, required=True)
    options.add_argument("--scene", action="append")
    options.add_argument("--size", default="1920x1080")
    options.add_argument("switches", nargs="*")
    given = sys.argv[1:]
    at = given.index("--") if "--" in given else len(given)
    args, extra = options.parse_args(given[:at]), given[at + 1:]
    known = switches()
    for name in "+".join(args.switches).split("+"):
        if name and name not in known:
            options.error(f"no switch {name}; there are {', '.join(known)}")
    program = build(args.renderer.resolve())
    order = [""] + (args.switches or [n for n in known if n not in IDLE]) + [""]
    failed = False
    for scene in args.scene or ["relief"]:
        results = {}
        plain = None
        for switch in order + order[::-1]:
            out = ROOT / "target/speed-pictures" / (switch or "plain")
            times, picture = run(program, scene, switch, args.size, extra, out)
            if times is None:
                print(f"{scene}: {switch or 'plain'} failed", file=sys.stderr)
                failed = True
                continue
            plain = plain or picture
            results.setdefault(switch, []).append((times, difference(plain, picture)))
        if "" not in results:
            continue
        mean = lambda rows, name: sum(t[name] for t, _ in rows) / len(rows)
        base = mean(results[""], WANTED[0])
        print(f"\n{scene}, {args.size}: GPU passes in ms, each run; CPU recording; picture")
        for switch, rows in results.items():
            each = " ".join(f"{t[WANTED[0]]:8.3f}" for t, _ in rows)
            change = (mean(rows, WANTED[0]) / base - 1) * 100
            pictures = " / ".join(sorted({d for _, d in rows}))
            print(f"{switch or 'plain':<34}{change:+7.1f} %  {each:<36}"
                  f"{mean(rows, WANTED[1]):7.3f}  {pictures}", flush=True)
    return failed


if __name__ == "__main__":
    sys.exit(main())
