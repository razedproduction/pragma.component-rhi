#!/usr/bin/env python3
"""The tests of the native provider on a software Vulkan driver: one build, then every suite in a
process of its own, some side by side. CI runs it on Linux and Windows; so can you:

  python tools/package_slang.py          # once: the compiler of the `slang` and `scan` suites
  xvfb-run -a -s '-screen 0 1280x800x24 -noreset' python tools/native_tests.py    # Linux
  python tools/native_tests.py --no-validation                                    # Windows

Every suite runs under the Khronos validation layer with synchronization validation, and its
log must show that the layer was active and reported nothing (tools/check_validation.py).
`--no-validation` leaves the layer out. The logs are in target/native/<suite>.log.

`--staged` runs the suites that move memory once more with `--cfg pragma_staging`: every
unmapped buffer is staged, as on a discrete GPU (DECISIONS.md #68), which the single memory type
of a software driver would not do by itself.

`--driver NAME` (default llvmpipe) is part of the name the adapter must have; `--driver ""`
takes any, for a run on a real GPU. llvmpipe never reports that a Win32 window changed its size or
is gone, so two window tests are left out there. `--only a,b` runs some suites, `--jobs N` so many at once.
"""

import argparse
import concurrent.futures
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "target" / "native"
ALL = ["--include-ignored"]
ONE = ["--test-threads=1"]
FACADE, LEAF = "pragma_rhi", "pragma_rhi_vk"

# name: (package, target, arguments of the test program, text the log must hold). Suites with a
# window run one after the other in a lane of their own; of the rest the longest come first.
WINDOWS = {
    "leaf": (LEAF, "lib", ALL + ONE, []),
    "window": (FACADE, "window", ["--ignored", "--skip", "measure"] + ONE,
               ["Native on Win32" if os.name == "nt" else "Native on Xcb"]),
}
# Window tests that wait for a report llvmpipe does not give on Win32 (DECISIONS.md #86).
UNREPORTED = ["a_resized_window_is_outdated_until_configured",
              "a_destroyed_window_is_a_surface_error"]
SUITES = {
    # Null and native run the same programs (DECISIONS.md #72 to #74).
    "lifetimes": (FACADE, "lifetimes", ALL + ONE, []),
    # Loads outside an image with every guard, and what each costs (DECISIONS.md #79).
    "guards": (FACADE, "lib", ["guards", "--ignored"] + ONE,
               ["load-cost scene=loads variant=Device"]),
    "headless": (FACADE, "headless", ALL, []),
    "slang": (FACADE, "slang", ["--ignored"], ["Bc1 exact"]),
    "scan": (FACADE, "scan", ["--ignored"], [
        "scan restart: zero compiler starts",
        "scan cold=1 warm=0 repaired=1 builds=8 alternating=8"]),
    "leaf-dispatch": (LEAF, "dispatch", ALL + ONE, []),
    "compute": (FACADE, "compute", ALL + ONE, []),
    "textures": (FACADE, "textures", ALL + ONE, []),
    "oracle": (FACADE, "oracle", ALL + ONE, []),
    "leaf-render": (LEAF, "render", ALL + ONE, []),
    "render": (FACADE, "render", ALL + ONE, []),
    "timing": (FACADE, "timing", ALL + ONE, []),
    "coupling": (FACADE, "coupling", ALL + ONE, []),
    # A frame of general shaders against the committed one (DECISIONS.md #64, #83).
    "admission": (FACADE, "admission", ALL + ONE, ["expected frame on "]),
    # Arrays of cube maps, by direction, layer and level (DECISIONS.md #87).
    "cube-arrays": (FACADE, "cube_arrays", ALL + ONE, []),
    # What the device has and what is left of it, printed for a person too (#88, #91).
    "capabilities": (FACADE, "capabilities", ALL + ONE,
                     ["memory: heap=", "format table:"]),
    # Copies of a part, depth clamp and attachments that are only read (#92 to #94).
    "depth": (FACADE, "depth", ALL + ONE, ["read-only depth, any texel: "]),
    # The same as on a driver without VK_EXT_load_store_op_none, as the GTX 650 is.
    "depth-stored": (FACADE, "depth", ALL + ONE, ["read-only depth, any texel: false"]),
    # Samples, bounded depth, halves and layers in shaders (#95 to #98).
    "reads": (FACADE, "reads", ALL + ONE, []),
    "limits": (FACADE, "limits", ALL + ONE, []),
    "empty-groups": (FACADE, "empty_groups", ALL + ONE, []),
    "object-cost": (FACADE, "object_cost", ALL + ONE, ["expected variant=change"]),
    # Compilation away from the calling thread (DECISIONS.md #77).
    "background": (FACADE, "lib", ["background", "--ignored"] + ONE, []),
    # Readbacks use their staging buffers again (DECISIONS.md #81).
    "uploads": (FACADE, "lib", ["upload", "--ignored"] + ONE, []),
    # More uploads and commands than one submission holds, and what fails alone (#112).
    "upload-limits": (FACADE, "uploads", ALL + ONE + ["--skip", "native_uploads_beyond"], []),
    "upload-flood": (FACADE, "uploads", ["native_uploads_beyond", "--ignored"] + ONE, []),
    # Pipeline jobs, and waits for a queue that is stuck: what it uses is left behind (#116, #117).
    "leaf-jobs": (LEAF, "lib", ["transfer::jobs", "--ignored"] + ONE, []),
    "leaf-waits": (LEAF, "lib", ["transfer::waits", "--ignored"] + ONE, []),
    # Query pools are replaced whole, and a loss found there is noted.
    "leaf-timestamps": (LEAF, "lib", ["transfer::timestamps", "--ignored"] + ONE, []),
    "pipeline": (FACADE, "pipeline", ["--ignored"] + ONE, []),
    "hang": (FACADE, "device_loss", ["--ignored"] + ONE, []),
    # The golden scenes, drawn by the facade and by the closed profile.
    "closed": (FACADE, "rhi_golden", ["--compare-closed", "target/slang"], ["Closed compute"]),
}
STAGED = ["headless", "oracle", "compute", "textures", "render", "limits", "timing",
          "leaf-dispatch", "leaf-render"]
EXTRA = {"depth-stored": {"PRAGMA_RHI_DEPTH_STORED": "1"}}  # more environment for a suite
# The layer walks every staged range at each of 2^18 barriers, which takes too long.
UNVALIDATED = ["upload-flood"]
NAMED = ["scan", "slang", "closed"]  # these print the adapter

SETTINGS = """khronos_validation.validate_sync = true
khronos_validation.report_flags = info,warn,error
khronos_validation.debug_action = VK_DBG_LAYER_ACTION_LOG_MSG
khronos_validation.log_filename = stdout
"""


def processor():
    """The CPU, which a software driver's pictures may depend on (DECISIONS.md #65)."""
    try:
        lines = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
        return next(line.split(":", 1)[1].strip() for line in lines if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def build(env):
    """The executables by (package, target)."""
    lines = []
    for cmd in (["test", "--no-run", "--lib", "--tests"], ["build", "--example", "rhi_golden"]):
        cmd = ["cargo", *cmd, "--workspace", "--message-format=json-render-diagnostics"]
        out = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True,
                             encoding="utf-8")
        if out.returncode != 0:
            sys.exit("the tests do not build")
        lines += out.stdout.splitlines()
    found = {}
    for line in lines:
        message = json.loads(line)
        if message.get("executable") and message.get("reason") == "compiler-artifact":
            target = message["target"]
            package = Path(message["manifest_path"]).parent.name
            name = "lib" if "lib" in target["kind"] else target["name"]
            found[package, name] = message["executable"]
    return found


def run(name, suite, executables, env, options):
    """Runs one suite and returns what is wrong with it."""
    package, target, arguments, expected = suite
    golden = target == "rhi_golden"
    command = [executables[package, target], *arguments]
    if not golden:
        command.append("--nocapture")
    validation = options.validation and name not in UNVALIDATED
    env = {**env, **EXTRA.get(name, {})}
    if not validation:
        env.pop("VK_INSTANCE_LAYERS", None)
    log = LOGS / f"{'staged-' if options.staged else ''}{name}.log"
    start = time.monotonic()
    with log.open("w", encoding="utf-8") as sink:
        try:
            code = subprocess.run(command, cwd=ROOT if golden else ROOT / "crates" / package,
                                  env=env, stdout=sink, stderr=subprocess.STDOUT,
                                  timeout=900).returncode
        except subprocess.TimeoutExpired:
            code = "no end after 900 s"
    text = log.read_text(encoding="utf-8", errors="replace")
    wrong = [] if code == 0 else [f"exit code {code}"]
    if "running 0 tests" in text:
        wrong.append("no test ran")
    wrong += [f"the log lacks `{line}`" for line in expected if line not in text]
    if name in NAMED and options.driver not in text:
        wrong.append(f"the adapter is not {options.driver}")
    if validation:
        check = subprocess.run([sys.executable, ROOT / "tools" / "check_validation.py", log],
                               capture_output=True, text=True)
        if check.returncode != 0:
            wrong.append(check.stderr.strip())
    print(f"{'FAILED' if wrong else 'ok':6} {name:14} {time.monotonic() - start:6.1f} s", flush=True)
    if wrong:
        tail = "\n".join(text.splitlines()[-80:])
        print(f"--- the end of {log.relative_to(ROOT)}\n{tail}\n--- {name}: {'; '.join(wrong)}",
              flush=True)
    return [f"{name}: {why}" for why in wrong]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-validation", dest="validation", action="store_false")
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("--driver", default="llvmpipe")
    parser.add_argument("--only", type=lambda names: names.split(","))
    parser.add_argument("--jobs", type=int, default=3)
    options = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    windows = {} if options.staged else dict(WINDOWS)
    if windows and os.name == "nt" and options.driver == "llvmpipe":
        package, target, arguments, expected = windows["window"]
        skips = [word for name in UNREPORTED for word in ("--skip", name)]
        windows["window"] = (package, target, arguments + skips, expected)
        print(f"left out on this driver: {', '.join(UNREPORTED)}")
    suites = {n: SUITES[n] for n in STAGED} if options.staged else SUITES
    if options.only:
        unknown = set(options.only) - set(windows) - set(suites)
        if unknown:
            sys.exit(f"no such suite: {', '.join(sorted(unknown))}")
        windows = {n: s for n, s in windows.items() if n in options.only}
        suites = {n: s for n, s in suites.items() if n in options.only}

    env = dict(os.environ)
    if options.staged:
        env["RUSTFLAGS"] = f"{env.get('RUSTFLAGS', '')} --cfg pragma_staging".strip()
        env["CARGO_TARGET_DIR"] = str(ROOT / "target" / "staged")
    print(f"processor: {processor()}")
    start = time.monotonic()
    executables = build(env)
    print(f"built in {time.monotonic() - start:.1f} s", flush=True)

    LOGS.mkdir(parents=True, exist_ok=True)
    if options.validation:
        settings = LOGS / "vk_layer_settings.txt"
        settings.write_text(SETTINGS, encoding="utf-8")
        env["VK_LAYER_SETTINGS_PATH"] = str(settings.parent)
        env["VK_INSTANCE_LAYERS"] = "VK_LAYER_KHRONOS_validation"
    wrong = []
    with concurrent.futures.ThreadPoolExecutor(options.jobs) as pool:
        def lane():
            return [why for name, suite in windows.items()
                    for why in run(name, suite, executables, env, options)]
        tasks = [pool.submit(lane)] if windows else []
        tasks += [pool.submit(run, n, s, executables, env, options) for n, s in suites.items()]
        for task in tasks:
            wrong += task.result()
    print(f"{len(windows) + len(suites)} suites in {time.monotonic() - start:.1f} s")
    if wrong:
        sys.exit("\n".join(wrong))


if __name__ == "__main__":
    main()
