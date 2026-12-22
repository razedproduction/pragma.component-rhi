"""Stage the pinned x86-64 compiler, notices and verified V2 variant offline."""
import hashlib
import pathlib
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

VERSION = "2026.24.2"
WINDOWS = sys.platform == "win32"
platform = "windows" if WINDOWS else "linux"
suffix = "zip" if WINDOWS else "tar.gz"
digest = {
    "windows": "fb138ece3d9d67ecd34006a19cd08e60e089e3bbe2fab6949f6ae7f09bada757",
    "linux": "3f44ec49175057f46ec4391d632c0ee32088e44c84b621694f744684cf39bafc",
}[platform]
root = pathlib.Path("target/slang").resolve()
root.mkdir(parents=True, exist_ok=True)
archive = root / f"sdk.{suffix}"
if not archive.exists():
    urllib.request.urlretrieve(
        f"https://github.com/shader-slang/slang/releases/download/v{VERSION}/"
        f"slang-{VERSION}-{platform}-x86_64.{suffix}", archive
    )
if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
    sys.exit("Invalid Slang archive")
if WINDOWS:
    with zipfile.ZipFile(archive) as package:
        package.extractall(root)
else:
    with tarfile.open(archive) as package:
        package.extractall(root, filter="data")
for notice in ("LICENSE", "LICENSES", "third-party-notices"):
    if not (root / notice).exists():
        sys.exit(f"Missing {notice}")

compiler = root / "bin" / ("slangc.exe" if WINDOWS else "slangc")
source = pathlib.Path("crates/pragma_rhi_vk/shaders")
out = root / "shaders"
out.mkdir(exist_ok=True)
for path in source.glob("*.slang"):
    shutil.copyfile(path, out / path.name)
args = (source / "integer.args").read_text().split()
subprocess.run([compiler, *args], cwd=out, check=True, timeout=30)
deps = (out / "deps").read_text().replace("\\:", ":").replace("\\\\", "\\").replace("\\ ", " ")
target, sep, paths = deps.partition(": ")
if target != "integer.spv" or not sep:
    sys.exit("Invalid compiler dependency output")
imports = []
for path in sorted(out.glob("*.slang")):
    if str(path) in paths:
        imports.append(path.name)
        paths = paths.replace(str(path), "", 1)
if paths.strip() or imports != ["arithmetic.slang", "integer.slang"]:
    sys.exit(f"Unexpected closure: {deps}")
manifest = "\n".join([VERSION, "compute", *args, *imports]) + "\n"
(out / "integer.manifest").write_text(manifest)
if manifest != (source / "integer.manifest").read_text():
    sys.exit("Review the generated variant manifest")
if (out / "integer.spv").read_bytes() != (source / "integer.spv").read_bytes():
    sys.exit("Unreviewed SPIR-V")
if (out / "integer.json").read_text() != (source / "integer.json").read_text():
    sys.exit("Unreviewed reflection")

# Reproduce scan and graphics references with the same arguments used on cache misses.
for stem in ("scan0","scan1","colorVS","colorPS","quadVS","quadPS","gradient"):
    shader = "scan" if stem.startswith("scan") else stem.rstrip("VPS")
    args = (source / f"{stem}.args").read_text().split()
    subprocess.run([compiler, *args], cwd=out, check=True, timeout=30)
    deps = (out / "deps").read_text().replace("\\:", ":").replace("\\\\", "\\").replace("\\ ", " ")
    if deps.strip() != f"{stem}.spv: {out / (shader + '.slang')}":
        sys.exit(f"Unexpected shader closure: {deps}")
    if (out / f"{stem}.spv").read_bytes() != (source / f"{stem}.spv").read_bytes():
        sys.exit(f"Unreviewed {stem} SPIR-V")
    if (out / f"{stem}.json").read_text() != (source / ("scan.json" if shader == "scan" else f"{stem}.json")).read_text():
        sys.exit(f"Unreviewed {stem} reflection")

# Reproduce the reviewed kernels and stages of the trusted-module registry (DECISIONS.md #53).
for stem in ("reduce", "scanblock", "scanadd", "particle", "clampargs", "texsample", "texstore",
             "drawclamp", "colorUniformVS", "particleVS", "particlePS"):
    args = (source / f"{stem}.args").read_text().split()
    subprocess.run([compiler, *args], cwd=out, check=True, timeout=30)
    deps = (out / "deps").read_text().replace("\\:", ":").replace("\\\\", "\\").replace("\\ ", " ")
    if deps.strip() != f"{stem}.spv: {out / args[0]}":
        sys.exit(f"Unexpected shader closure: {deps}")
    if (out / f"{stem}.spv").read_bytes() != (source / f"{stem}.spv").read_bytes():
        sys.exit(f"Unreviewed {stem} SPIR-V")
    if (out / f"{stem}.json").read_text() != (source / f"{stem}.json").read_text():
        sys.exit(f"Unreviewed {stem} reflection")

# Reproduce the application shaders of the admission tests (DECISIONS.md #64). A line of an
# `.args` file is one run of the compiler.
source = pathlib.Path("crates/pragma_rhi/tests/shaders")
out = root / "admission"
outputs = set()
for path in sorted(source.glob("*.slang")):
    (out / path.stem).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, out / path.name)
    for line in path.with_suffix(".args").read_text().splitlines():
        args = line.split()
        subprocess.run([compiler, *args], cwd=out, check=True, timeout=30, capture_output=True)
        name = args[args.index("-o") + 1]
        outputs.add(source / name)
        if (out / name).read_bytes() != (source / name).read_bytes():
            sys.exit(f"Unreviewed {name}")
if outputs != set(source.rglob("*.spv")):
    sys.exit("A test shader binary without a source")
