"""Build, check and checksum MemKernel release assets (stdlib only, needs Python 3.11+).

Run it on the platform that built the binaries, with the Python the wheel is for (3.12):

    python scripts/package_release.py wheel                                 # memkernel-<ver>-cp312-cp312-<platform>.whl
    python scripts/package_release.py sdk --variant cpu                     # memkernel-<ver>-<os>-<arch>-cpu.zip / .tar.gz
    python scripts/package_release.py sdk --variant cuda13-sm86_120-py312   # CUDA archive
    python scripts/package_release.py source                                # memkernel-<ver>.tar.gz
    python scripts/package_release.py check dist/*                          # linkage + install / compile / run
    python scripts/package_release.py checksums                             # SHA256SUMS.txt over every asset in dist/

Text files and Python sources always come from the committed HEAD, so nothing untracked (.env, data/,
runs/) can end up in an asset. Only the compiled binaries are read from the build directories.

External tools: git; pip (wheel only); dumpbin on Windows, readelf/strip/patchelf/ldd on Linux,
otool/strip/install_name_tool/codesign on macOS. `check` on an SDK archive also needs a C compiler.
"""
from __future__ import annotations

import argparse
import base64
import glob
import hashlib
import io
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WIN, MAC = sys.platform == "win32", sys.platform == "darwin"
PLATFORM = "win-x64" if WIN else "macos-arm64" if MAC else f"linux-{platform.machine()}"  # x86_64 or aarch64
SELF = "@loader_path" if MAC else "$ORIGIN"
EXT_SUFFIX = sysconfig.get_config_var("EXT_SUFFIX")
SDK_FILES = ["CHANGELOG.md", "LICENSE", "README.md", "configs", "examples", "include"]

# Libraries an asset may expect on the user's machine. Everything else has to be inside the asset.
SYSTEM_LIBS = re.compile(
    r"(kernel32|advapi32|winhttp|ws2_32|python3\d+|msvcp140(_\w+)?|vcruntime140(_1)?|vcomp140|api-ms-win-[\w-]+)\.dll"
    if WIN else
    r"/usr/lib/.+|/System/Library/.+"
    if MAC else
    r"(ld-linux-(x86-64|aarch64)|libc|libm|libdl|librt|libpthread|libstdc\+\+|libgcc_s|libgomp)\.so\.\d+",
    re.IGNORECASE,
)
CUDA_LIBS = re.compile(r"(cublas|cublasLt|cudart)64_\d+\.dll|nvcuda\.dll|lib(cudart|cublas|cublasLt|cuda)\.so\.\d+", re.IGNORECASE)


def fail(msg: str) -> None:
    sys.exit(f"error: {msg}")


def run(*cmd, **kw) -> str:
    """Run a command, stop on failure, return its stdout."""
    res = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, encoding="utf-8", errors="replace", **kw)
    if res.returncode != 0:
        fail(f"{' '.join(map(str, cmd))} exited with {res.returncode}\n{res.stdout}")
    return res.stdout


def version() -> str:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


# ---------------------------------------------------------------- reading and fixing binaries
def dumpbin() -> str:
    found = shutil.which("dumpbin")
    if not found:
        vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
        hits = run(vswhere, "-latest", "-products", "*", "-find", "VC/Tools/MSVC/**/bin/Hostx64/x64/dumpbin.exe").splitlines()
        found = hits[-1] if hits else fail("dumpbin not found; install the Visual Studio C++ tools")
    return found


def needed(binary: Path) -> list[str]:
    """Names of the libraries a binary links to, exactly as recorded in it."""
    if WIN:
        return re.findall(r"^\s+(\S+\.dll)\s*$", run(dumpbin(), "/nologo", "/dependents", binary), re.MULTILINE | re.IGNORECASE)
    if MAC:
        own_id = run("otool", "-D", binary).splitlines()[1:]
        deps = re.findall(r"^\s+(.+) \(compatibility", run("otool", "-L", binary), re.MULTILINE)
        return [d for d in deps if d not in own_id]
    return re.findall(r"\(NEEDED\).*\[(.+)\]", run("readelf", "-dW", binary))


def rpaths(binary: Path) -> list[str]:
    if WIN:
        return []
    if MAC:
        return re.findall(r"^\s+path (.+) \(offset \d+\)", run("otool", "-l", binary), re.MULTILINE)
    return [p for m in re.findall(r"\((?:RUNPATH|RPATH)\).*\[(.*)\]", run("readelf", "-dW", binary)) for p in m.split(":")]


def macos_target(binary: Path) -> tuple[int, int]:
    m = re.search(r"\bminos (\d+)\.(\d+)", run("otool", "-l", binary))
    return (int(m[1]), int(m[2])) if m else fail(f"{binary.name}: no LC_BUILD_VERSION")


def copy_binary(src: Path, dst: Path, *paths: str) -> None:
    """Copy a binary and make it relocatable: drop symbols and look for libraries only in `paths`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    if WIN:
        return
    dst.chmod(0o755)
    if MAC:
        run("strip", "-x", dst, stderr=subprocess.STDOUT)  # warns that it drops the old signature
        # Two steps: install_name_tool refuses to delete and add the same path in one call.
        for flag, values in (("-delete_rpath", dict.fromkeys(rpaths(dst))), ("-add_rpath", paths)):
            edits = [arg for path in values for arg in (flag, path)]
            if edits:
                run("install_name_tool", *edits, dst, stderr=subprocess.STDOUT)
        run("codesign", "--force", "--sign", "-", dst)  # edits above invalidate the ad-hoc signature arm64 requires
    else:
        run("strip", "--strip-unneeded", dst)
        run("patchelf", "--set-rpath", ":".join(paths), dst)


def collect(roots: list[Path], lib_dir: Path, cuda: bool) -> dict[str, Path]:
    """Every library from `lib_dir` that `roots` need, directly or not: {name used by the linker: file}."""
    found: dict[str, Path] = {}
    queue = list(roots)
    while queue:
        binary = queue.pop()
        for dep in needed(binary):
            name = dep.removeprefix("@rpath/")
            if name in found or name in {r.name for r in roots}:
                continue
            if (lib_dir / name).is_file():
                found[name] = lib_dir / name
                queue.append(found[name])
            elif not (SYSTEM_LIBS.fullmatch(dep) or (cuda and CUDA_LIBS.fullmatch(dep))):
                fail(f"{binary} needs {dep}, which is neither in {lib_dir} nor an allowed system library")
    return dict(sorted(found.items()))


# ---------------------------------------------------------------- building assets
def export_head(dst: Path, *paths: str) -> None:
    """Unpack the committed files at HEAD (never the working tree) with LF line endings."""
    cmd = ["git", "-C", str(ROOT), "-c", "core.autocrlf=false", "archive", "--format=tar", "HEAD", *paths]
    data = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(dst, filter="data")


def native_module(args) -> Path:
    path = args.native or ROOT / "memkernel" / f"_native{EXT_SUFFIX}"
    return path if path.is_file() else fail(f"{path} not found; build cpp/ with this Python first")


def core_library(args) -> Path:
    path = args.build_dir / ("memkernel.dll" if WIN else "libmemkernel.dylib" if MAC else "libmemkernel.so")
    return path if path.is_file() else fail(f"{path} not found; pass --build-dir")


def build_wheel(args) -> Path:
    native = native_module(args)
    roots = [native] + ([core_library(args)] if WIN else [])
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        export_head(tmp / "src")
        run(sys.executable, "-m", "pip", "wheel", "--quiet", "--no-deps", "-w", tmp, tmp / "src")
        tree = tmp / "tree"
        with zipfile.ZipFile(next(tmp.glob("*.whl"))) as zf:
            zf.extractall(tree)

        pkg = tree / "memkernel"
        for root in roots:
            copy_binary(root, pkg / root.name, SELF)
        for name, path in collect(roots, args.llama_bin, cuda=False).items():
            copy_binary(path, pkg / name, SELF)

        plat = "win_amd64" if WIN else f"linux_{platform.machine()}"
        if MAC:
            plat = "macosx_{}_{}_arm64".format(*macos_target(pkg / native.name))
        tag = f"cp{sys.version_info[0]}{sys.version_info[1]}"
        tag = f"{tag}-{tag}-{plat}"
        info = next(tree.glob("*.dist-info"))
        (info / "WHEEL").write_bytes(f"Wheel-Version: 1.0\nGenerator: memkernel-release\nRoot-Is-Purelib: false\nTag: {tag}\n".encode())

        record = info / "RECORD"
        files = sorted(p for p in tree.rglob("*") if p.is_file() and p != record)
        rows = []
        for p in files:
            digest = base64.urlsafe_b64encode(hashlib.sha256(p.read_bytes()).digest()).rstrip(b"=").decode()
            rows.append(f"{p.relative_to(tree).as_posix()},sha256={digest},{p.stat().st_size}\n")
        rows.append(f"{record.relative_to(tree).as_posix()},,\n")
        record.write_bytes("".join(rows).encode())

        out = args.out / f"memkernel-{version()}-{tag}.whl"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in [*files, record]:
                zf.write(p, p.relative_to(tree).as_posix())
    return out


def build_sdk(args) -> Path:
    core, native = core_library(args), native_module(args)
    name = f"memkernel-{version()}-{PLATFORM}-{args.variant}"
    with tempfile.TemporaryDirectory() as td:
        top = Path(td) / name
        export_head(top, *SDK_FILES)
        copy_binary(core, top / "lib" / core.name, SELF)
        if WIN:
            shutil.copy2(core.with_suffix(".lib"), top / "lib")
        copy_binary(native, top / "python" / native.name, SELF, f"{SELF}/../lib")
        for path in collect([core, native], args.llama_bin, cuda=args.variant.startswith("cuda")).values():
            real = path.resolve()
            copy_binary(real, top / "lib" / real.name, SELF)
            for link in path.parent.iterdir():  # keep libggml.so -> libggml.so.1 -> libggml.so.1.3.0
                if link.is_symlink() and link.resolve() == real:
                    (top / "lib" / link.name).symlink_to(os.readlink(link))

        if WIN:
            out = args.out / f"{name}.zip"
            with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
                for p in sorted(p for p in top.rglob("*") if p.is_file()):
                    zf.write(p, p.relative_to(td).as_posix())
        else:
            def anonymous(ti: tarfile.TarInfo) -> tarfile.TarInfo:
                ti.uid = ti.gid = 0
                ti.uname = ti.gname = "root"
                return ti

            out = args.out / f"{name}.tar.gz"
            with tarfile.open(out, "w:gz") as tar:
                tar.add(top, name, filter=anonymous)
    return out


def build_source(args) -> Path:
    name = f"memkernel-{version()}"
    out = args.out / f"{name}.tar.gz"
    run("git", "-C", ROOT, "-c", "core.autocrlf=false", "archive", "--format=tar.gz", f"--prefix={name}/", "-o", out.resolve(), "HEAD")
    return out


def write_checksums(args) -> Path:
    assets = sorted(args.out.glob("memkernel-*"))
    if not assets:
        fail(f"no memkernel-* files in {args.out}")
    out = args.out / "SHA256SUMS.txt"
    out.write_bytes("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in assets).encode())
    print(out.read_text(), end="")
    return out


# ---------------------------------------------------------------- checking finished assets
def check_linkage(tree: Path, cuda: bool) -> None:
    """Every library a packaged binary needs is in the package or an allowed system library."""
    pattern = r".+\.(dll|pyd)" if WIN else r".+\.(so|dylib)(\.\d+)*"
    binaries = [p for p in sorted(tree.rglob("*")) if p.is_file() and not p.is_symlink() and re.fullmatch(pattern, p.name)]
    if not binaries:
        fail(f"no binaries in {tree}")
    for binary in binaries:
        paths = rpaths(binary)
        if any(not (p == SELF or p.startswith(SELF + "/")) for p in paths):
            fail(f"{binary.name}: build path left in rpath {paths}")
        dirs = [binary.parent / p.replace(SELF, ".") for p in paths] or [binary.parent, tree / "lib"]
        deps = needed(binary)
        for dep in deps:
            bundled = any((d / dep.removeprefix("@rpath/")).is_file() for d in dirs)
            if MAC:
                bundled = bundled and dep.startswith("@rpath/")
            if not (bundled or SYSTEM_LIBS.fullmatch(dep) or (cuda and CUDA_LIBS.fullmatch(dep))):
                fail(f"{binary.name}: {dep} is not bundled and not an allowed system library")
        print(f"  {binary.relative_to(tree).as_posix()}: {', '.join(deps)}  rpath={paths}")
        if MAC:
            run("codesign", "--verify", "--strict", binary)
        elif not WIN:
            missing = [line.strip() for line in run("ldd", binary).splitlines() if "not found" in line]
            if missing:
                fail(f"{binary.name}: ldd: {missing}")
    if MAC:
        targets = {macos_target(b) for b in binaries}
        print(f"  macOS deployment targets: {sorted(targets)}")
        if len(targets) != 1:
            fail("binaries have different deployment targets")


def clean_env(cuda: bool) -> dict[str, str]:
    drop = {"PYTHONPATH", "PYTHONHOME", "MEMKERNEL_DLL_DIR", "LLAMA_CPP_BIN_DIR", "DYLD_LIBRARY_PATH"} | (set() if cuda else {"LD_LIBRARY_PATH"})
    return {k: v for k, v in os.environ.items() if k not in drop}


def check_wheel(wheel: Path, tmp: Path) -> None:
    with zipfile.ZipFile(wheel) as zf:
        zf.extractall(tmp / "tree")
    check_linkage(tmp / "tree", cuda=False)
    if MAC and "macosx_{}_{}_arm64".format(*macos_target(next(tmp.glob("tree/memkernel/_native*")))) not in wheel.name:
        fail(f"{wheel.name}: platform tag does not match the deployment target")

    run(sys.executable, "-m", "venv", tmp / "venv")
    bin_dir = tmp / "venv" / ("Scripts" if WIN else "bin")
    kw = {"cwd": tmp, "env": clean_env(cuda=False)}
    run(bin_dir / "python", "-m", "pip", "install", "--quiet", "--disable-pip-version-check", wheel, **kw)
    print(run(bin_dir / "memkernel", "layout", "--kb", "128", **kw))
    run(bin_dir / "memkernel", "audit", **kw)
    where = run(bin_dir / "python", "-c", "import memkernel._native as n; print(n.__file__)", **kw).strip()
    if not Path(where).resolve().is_relative_to((tmp / "venv").resolve()):
        fail(f"memkernel._native came from {where}")
    print(f"  imported {where}")


def check_sdk(archive: Path, tmp: Path) -> None:
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(tmp)
    else:
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
    top = next(p for p in tmp.iterdir() if p.is_dir())
    cuda = "-cuda" in archive.name
    env = clean_env(cuda)
    check_linkage(top, cuda)

    dll_dirs = [lib := top / "lib"]
    if WIN and cuda:  # same lookup as memkernel/__init__.py
        toolkits = [env["CUDA_PATH"]] if env.get("CUDA_PATH") else sorted(glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*"), reverse=True)
        dll_dirs += [Path(t) / d for t in toolkits for d in ("bin", "bin/x64")]

    # Compile the C ABI test the way a user of the archive would, against its header and library only.
    src, exe = ROOT / "cpp" / "tests" / "test_capi.c", tmp / "test_capi.exe"
    if WIN:
        if not shutil.which("cl"):
            fail("cl not found; run this from the x64 Native Tools Command Prompt")
        run("cl", "/nologo", "/utf-8", "/std:c11", "/D_CRT_SECURE_NO_WARNINGS", f"/I{top / 'include'}", src, f"/Fe{exe}",
            "/link", lib / "memkernel.lib", "ws2_32.lib", cwd=tmp)
        env["PATH"] = os.pathsep.join([*map(str, dll_dirs), env["PATH"]])
    else:
        run("cc", "-std=gnu11", f"-I{top / 'include'}", src, f"-L{lib}", "-lmemkernel", "-lpthread", "-lm", f"-Wl,-rpath,{lib}", "-o", exe)
    print(" ", run(exe, cwd=tmp, env=env).strip())

    code = (
        "import os, sys\n"
        "keep = [os.add_dll_directory(d) for d in sys.argv[2:] if os.name == 'nt' and os.path.isdir(d)]\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import _native; print(_native.__file__)\n"
    )
    print("  imported", run(sys.executable, "-c", code, top / "python", *dll_dirs, cwd=tmp, env=env).strip())


def check(args) -> None:
    files = [Path(f).resolve() for pattern in args.files for f in (glob.glob(pattern) or [pattern])]
    for f in files:
        print(f"== {f.name} ({f.stat().st_size:,} bytes)", flush=True)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            if f.suffix == ".whl":
                check_wheel(f, Path(td))
            elif f"-{PLATFORM}-" in f.name:
                check_sdk(f, Path(td))
            else:
                fail(f"cannot check {f.name} on {PLATFORM}")
    print("all checks passed")


def check_version(args) -> None:
    """The version is written in three files; a release tag must match all of them."""
    ver = version()
    header = (ROOT / "include/memkernel.h").read_text(encoding="utf-8")
    init = (ROOT / "memkernel/__init__.py").read_text(encoding="utf-8")
    seen = {
        "memkernel/__init__.py __version__": re.search(r'^__version__ = "(.+)"', init, re.MULTILINE)[1],
        "include/memkernel.h MK_VERSION_STRING": re.search(r'MK_VERSION_STRING "(.+)"', header)[1],
        "include/memkernel.h MK_VERSION_MAJOR/MINOR/PATCH": ".".join(
            re.search(rf"MK_VERSION_{part}\s+(\d+)", header)[1] for part in ("MAJOR", "MINOR", "PATCH")),
    }
    if args.tag:
        seen["git tag"] = args.tag.removeprefix("v")
    wrong = [f"{where} is {got}, pyproject.toml is {ver}" for where, got in seen.items() if got != ver]
    if args.tag and wrong:
        fail("; ".join(wrong))
    for msg in wrong:  # only a warning before tagging, so that a half-done version bump does not block CI
        print(f"::warning::{msg}")
    print(f"version {ver}")


def print_notes(args) -> None:
    """The CHANGELOG.md section of the current version, as a first draft of the release notes."""
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    m = re.search(rf"^## v{re.escape(version())}\b.*?\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    print(m[1].strip() if m else fail(f"CHANGELOG.md has no section for v{version()}"))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", newline="\n", line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("wheel", build_wheel), ("sdk", build_sdk), ("source", build_source), ("checksums", write_checksums)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--out", type=Path, default=ROOT / "dist", help="asset directory (default: dist/)")
        if name in ("wheel", "sdk"):
            p.add_argument("--build-dir", type=Path, default=ROOT / "build" / PLATFORM.split("-")[0], help="CMake build directory of cpp/")
            p.add_argument("--llama-bin", type=Path, help="directory with the llama.cpp shared libraries",
                           default=ROOT.parent / "llama.cpp" / ("build-memkernel-win" if WIN else "build-memkernel") / "bin")
            p.add_argument("--native", type=Path, help="compiled _native module (default: the one in memkernel/)")
        if name == "sdk":
            p.add_argument("--variant", required=True, help="cpu, metal or cuda13-sm86_120-py312")
    p = sub.add_parser("check")
    p.set_defaults(fn=check)
    p.add_argument("files", nargs="+")
    p = sub.add_parser("version")
    p.set_defaults(fn=check_version)
    p.add_argument("--tag", help="release tag that must match, for example v1.2.0")
    sub.add_parser("notes").set_defaults(fn=print_notes)

    args = ap.parse_args()
    if hasattr(args, "out"):
        args.out.mkdir(parents=True, exist_ok=True)
    result = args.fn(args)
    if result:
        print(f"{result} ({result.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
