#!/usr/bin/env python3
"""Run the pinned clang-tidy over NInfer's C++ and CUDA translation units.

clang-tidy needs a configured CMake tree (compile_commands.json) and the CUDA toolkit, so like
run-unit-tests.sh this prefers the ninfer-builder container (./scripts/dev-setup.sh) and
re-executes itself there. nvcc compile commands are rewritten into clang CUDA commands for
sm_120a, so kernels, launchers, and host code are analyzed by the same configuration
(.clang-tidy). Diagnostics from headers are reported once, not once per including TU.

Run from a git worktree under the main checkout (the builder mounts the main checkout at /src),
the runner analyzes that worktree: git runs on the host, which the builder cannot do for a
worktree, and the changed lines are passed to the builder-side run.

Usage:
  ./scripts/run-clang-tidy.py                    # every project TU: the gate, zero findings
  ./scripts/run-clang-tidy.py --changed          # diagnostics on lines changed vs. origin/HEAD
  ./scripts/run-clang-tidy.py --changed HEAD~3   # diagnostics on lines changed since a ref
  ./scripts/run-clang-tidy.py src/serve/foo.cpp  # named TUs (headers select their includers)

--changed analyzes every TU that is or includes a changed file and reports only diagnostics on
changed lines, as a fast check while iterating. The full run is the gate: a change can expose a
path-sensitive analyzer finding on a line it did not touch. Exit status is 1 when any diagnostic
is reported. The clang-tidy version is pinned below (the Dockerfile build stage
installs the same version); see docs/maintainer/code-quality.md.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

CLANG_TIDY_VERSION = "22.1.8"
CUDA_ARCH = "sm_120a"
ROOT = Path(__file__).resolve().parent.parent
BUILDER = os.environ.get("NINFER_DEV_CONTAINER", "ninfer-builder")
SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cu"}
HEADER_SUFFIXES = {".h", ".hpp", ".cuh"}
EXCLUDED_PREFIXES = ("third_party/",)
DIAGNOSTIC = re.compile(
    r"^(?P<path>[^\s:][^:]*):(?P<line>\d+):\d+: (?:warning|error): .*\[[\w.,-]+\]$"
)
HUNK = re.compile(r"^@@ -\S+ \+(?P<start>\d+)(?:,(?P<count>\d+))? @@")
# nvcc arguments that carry over to clang unchanged; every other nvcc flag is dropped.
NVCC_KEEP_WITH_VALUE = {"-I", "-isystem", "-D", "-U", "-include"}
NVCC_KEEP_PREFIX = ("-I", "-D", "-U", "-std=", "-O")
# Device index arithmetic is 32-bit by design and bounded by each kernel's documented shape
# contract, so the widening checks apply to host translation units only (see .clang-tidy).
CUDA_DISABLED_CHECKS = (
    "-bugprone-implicit-widening-of-multiplication-result,-bugprone-misplaced-widening-cast"
)


def in_container() -> bool:
    return Path("/.dockerenv").exists() or Path("/run/.containerenv").exists()


def builder_running() -> bool:
    if shutil.which("docker") is None:
        return False
    probe = subprocess.run(
        ["docker", "inspect", "-f", "{{.State.Running}}", BUILDER],
        capture_output=True,
        text=True,
        check=False,
    )
    return probe.stdout.strip() == "true"


def container_checkout_root() -> Path:
    """The path inside the builder of this checkout, which may be a worktree of the mounted one.

    The builder bind-mounts the main checkout at /src, and a worktree's `.git` file names a host
    path that git cannot follow there, so the checkout is located through that mount.
    """
    mounts = subprocess.run(
        [
            "docker",
            "inspect",
            "-f",
            "{{range .Mounts}}{{.Destination}}={{.Source}}\n{{end}}",
            BUILDER,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    source = next((Path(m.split("=", 1)[1]) for m in mounts if m.startswith("/src=")), None)
    if source is None:
        sys.exit(f"container {BUILDER} has no /src mount")
    try:
        return Path("/src", ROOT.relative_to(source.resolve()))
    except ValueError:
        sys.exit(f"{ROOT} is outside the builder's /src mount ({source}); it cannot be analyzed")


def find_clang_tidy() -> str:
    candidates = [os.environ.get("NINFER_CLANG_TIDY"), "/opt/ninfer-lint/bin/clang-tidy"]
    candidates.append(shutil.which("clang-tidy"))
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            version = subprocess.run(
                [candidate, "--version"], capture_output=True, text=True, check=True
            ).stdout
            if f"version {CLANG_TIDY_VERSION}" in version:
                return candidate
            sys.exit(
                f"{candidate} is not clang-tidy {CLANG_TIDY_VERSION}:\n{version}"
                f"Install it with: python3 -m pip install clang-tidy=={CLANG_TIDY_VERSION}"
            )
    sys.exit(
        f"clang-tidy {CLANG_TIDY_VERSION} not found; start the builder (./scripts/dev-setup.sh), "
        f"rebuild its image (NINFER_REBUILD_BUILDER=1 ./scripts/dev-setup.sh), or set "
        f"NINFER_CLANG_TIDY"
    )


def default_build_dir() -> Path:
    if Path("/build/compile_commands.json").is_file():
        return Path("/build")
    return ROOT / "build"


def require_matching_tree(build: Path) -> None:
    """Exit unless `build` was configured from this checkout.

    A tree configured from another checkout (the default /build belongs to the main one) lists
    only that checkout's files, so every file here would silently be treated as not compiled.
    """
    cache = build / "CMakeCache.txt"
    home = None
    if cache.is_file():
        for line in cache.read_text().splitlines():
            if line.startswith("CMAKE_HOME_DIRECTORY:"):
                home = line.split("=", 1)[1]
    if home is None or Path(home).resolve() != ROOT:
        sys.exit(
            f"{build} was configured from {home or 'an unknown source'}, not from {ROOT}; "
            "pass -p with a CMake tree configured from this checkout"
        )


def project_relative(path: Path) -> str | None:
    try:
        relative = path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return None
    if relative.startswith(EXCLUDED_PREFIXES):
        return None
    return relative


def nvcc_to_clang(arguments: list[str], nvcc: str, source: str) -> list[str]:
    cuda_path = Path(nvcc).resolve().parent.parent
    translated = [
        "clang++",
        "-x",
        "cuda",
        f"--cuda-gpu-arch={CUDA_ARCH}",
        f"--cuda-path={cuda_path}",
        "-nocudalib",
        "-Wno-unknown-cuda-version",
        # clang 22 cannot name CUDA 13.1 and would lower <<<>>> through the pre-9.2
        # cudaConfigureCall API; its newest known SDK selects the current launch API.
        "-Xclang",
        "-target-sdk-version=12.8",
    ]
    # nvcc adds the CCCL headers (cub, thrust, libcu++) implicitly; clang needs them explicit.
    if (cuda_path / "include" / "cccl").is_dir():
        translated += ["-isystem", str(cuda_path / "include" / "cccl")]
    index = 1
    while index < len(arguments):
        argument = arguments[index]
        if argument in NVCC_KEEP_WITH_VALUE and index + 1 < len(arguments):
            translated += [argument, arguments[index + 1]]
            index += 2
            continue
        if argument.startswith(NVCC_KEEP_PREFIX):
            translated.append(argument)
        index += 1
    translated += ["-c", source]
    return translated


def semantic_arguments(arguments: list[str]) -> list[str]:
    """A compile command without its output and dependency-file arguments."""
    kept: list[str] = []
    skip = False
    for argument in arguments:
        if skip:
            skip = False
        elif argument in ("-o", "-MF", "-MT", "-MQ"):
            skip = True
        elif argument not in ("-MD", "-MMD") and not argument.startswith(("-o", "-MF", "-MT")):
            kept.append(argument)
    return kept


def translate_database(build: Path, output: Path) -> dict[str, list[Path]]:
    """Write clang-compatible compile databases; return each project TU's databases by path.

    A source compiled by several targets with different definitions (a Qwen4-family runtime file,
    compiled once per leaf) has one distinct compile command per configuration. A database holds
    one command per file, so configuration i of every file goes into database i, and each such TU
    is analyzed once per configuration.
    """
    entries = json.loads((build / "compile_commands.json").read_text())
    translated: dict[str, list[dict]] = {}
    for entry in entries:
        source = Path(entry["directory"], entry["file"])
        relative = project_relative(source)
        if relative is None or source.suffix not in SOURCE_SUFFIXES:
            continue
        arguments = entry.get("arguments") or shlex.split(entry["command"])
        if Path(arguments[0]).name == "nvcc":
            arguments = nvcc_to_clang(arguments, arguments[0], str(source))
        else:
            # Host flags understood only by GCC (e.g. -Wduplicated-cond) are not errors here.
            arguments = [*arguments, "-Wno-unknown-warning-option"]
        command = {"directory": entry["directory"], "file": str(source), "arguments": arguments}
        variants = translated.setdefault(relative, [])
        # Targets that compile a file with the same flags differ only in their output files.
        if all(
            semantic_arguments(v["arguments"]) != semantic_arguments(arguments) for v in variants
        ):
            variants.append(command)
    if not translated:
        sys.exit(f"{build}/compile_commands.json lists no translation unit of {ROOT}")
    databases: list[Path] = []
    for index in range(max(len(variants) for variants in translated.values())):
        directory = output if index == 0 else output / f"configuration-{index}"
        directory.mkdir(parents=True, exist_ok=True)
        commands = [variants[index] for variants in translated.values() if index < len(variants)]
        # Write then rename, so concurrent runs never read a partially written database.
        staging = directory / f"compile_commands.json.{os.getpid()}"
        staging.write_text(json.dumps(commands, indent=1))
        staging.replace(directory / "compile_commands.json")
        databases.append(directory)
    return {name: databases[: len(variants)] for name, variants in translated.items()}


def include_index() -> dict[str, set[str]]:
    """Map each project file to the project files it includes, resolved from `#include` text.

    A quoted include is resolved relative to the including file's directory first. Any other
    include (and a quoted one that does not resolve that way) names every project file whose path
    ends with the included path at a directory boundary, which is how the include directories
    resolve it; this can over-select. An include no project file matches (system headers) is
    ignored, so only includes spelled out in text are seen: a header named by a macro is not.
    """
    include = re.compile(r'^\s*#\s*include\s*(["<])([^>"]+)[>"]', re.MULTILINE)
    skipped = {"out", "build", "models", "sessions", "plans", "node_modules"}
    texts: dict[str, list[tuple[str, str]]] = {}
    for directory, names, files in os.walk(ROOT):
        names[:] = [n for n in names if not n.startswith(".") and n not in skipped]
        for name in files:
            if Path(name).suffix in SOURCE_SUFFIXES | HEADER_SUFFIXES:
                relative = project_relative(Path(directory, name))
                if relative is not None:
                    text = Path(directory, name).read_text(errors="replace")
                    texts[relative] = include.findall(text)
    index: dict[str, set[str]] = {file: set() for file in texts}
    for file, includes in texts.items():
        for delimiter, target in includes:
            if delimiter == '"':
                sibling = posixpath.normpath(posixpath.join(posixpath.dirname(file), target))
                if sibling in texts:
                    index[file].add(sibling)
                    continue
            index[file] |= {t for t in texts if t == target or t.endswith("/" + target)}
    return index


def text_includers(header: str, index: dict[str, set[str]], sources: set[str]) -> set[str]:
    """TUs that include `header` directly or through other headers, per `include_index`.

    Only `SOURCE_SUFFIXES` and `HEADER_SUFFIXES` files are scanned, so a header included only by
    `.hip` files (the HIP-enabled build's sources) has no includer here.
    """
    closure = {header}
    pending = [header]
    while pending:
        target = pending.pop()
        for file, included in index.items():
            if target in included and file not in closure:
                closure.add(file)
                pending.append(file)
    return closure & sources


def header_includers(
    build: Path, headers: set[str], sources: set[str]
) -> tuple[set[str], set[str]]:
    """Map changed headers to the TUs that include them, and list the headers no TU includes.

    Ninja's recorded dependencies are exact but exist only for built TUs; a header they never
    mention (an unbuilt tree, or a newly added header) is resolved by include text instead, so
    that it is never silently left unanalyzed. A header that neither finds an includer is
    returned as unanalyzed.
    """
    if not headers:
        return set(), set()
    deps = subprocess.run(
        ["ninja", "-C", str(build), "-t", "deps"], capture_output=True, text=True, check=False
    )
    if deps.returncode != 0:
        sys.exit("header changes need a configured Ninja tree; `ninja -t deps` failed")
    selected: set[str] = set()
    known: set[str] = set()
    current: list[str] = []
    for line in [*deps.stdout.splitlines(), ""]:
        if line and not line.startswith(" "):
            current = []
            continue
        if line.strip():
            current.append(line.strip())
            continue
        if not current:
            continue
        paths = {project_relative(Path(build, dep)) for dep in current}
        known |= paths
        if paths & headers:
            selected |= paths & sources
        current = []
    unrecorded = headers - known
    unanalyzed: set[str] = set()
    if unrecorded:
        print(
            f"clang-tidy: no recorded dependencies for {len(unrecorded)} changed header(s) "
            "(unbuilt tree?); selecting includers by include text",
            file=sys.stderr,
        )
        index = include_index()
        for header in unrecorded:
            includers = text_includers(header, index, sources)
            selected |= includers
            if not includers:
                unanalyzed.add(header)
    return selected, unanalyzed


# The builder container runs as root over a bind-mounted checkout owned by the host user, which
# git rejects as dubious ownership unless the directory is declared safe.
GIT = ["git", "-c", f"safe.directory={ROOT}", "-C", str(ROOT)]


def changed_lines(base: str | None) -> dict[str, set[int] | None]:
    """Changed project files mapped to their added or modified lines (None: the whole file)."""
    # The default base is the remote's default branch, so a feature branch is checked as a whole.
    merge_base = subprocess.run(
        [*GIT, "merge-base", "HEAD", base or "origin/HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if merge_base.returncode != 0:
        sys.exit(
            f"cannot find a merge base with {base or 'origin/HEAD'}; pass --changed REF "
            "(or run `git remote set-head origin --auto`)"
        )
    merge_base = merge_base.stdout.strip()
    diff = subprocess.run(
        [*GIT, "diff", "-U0", "--no-color", "--diff-filter=d", merge_base],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    changed: dict[str, set[int] | None] = {}
    current: set[int] | None = None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            name = line[len("+++ b/") :]
            current = (
                None if name.startswith(EXCLUDED_PREFIXES) else changed.setdefault(name, set())
            )
        elif current is not None and (hunk := HUNK.match(line)):
            start = int(hunk["start"])
            current.update(range(start, start + int(hunk["count"] or 1)))
    untracked = subprocess.run(
        [*GIT, "ls-files", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    for name in untracked:
        if not name.startswith(EXCLUDED_PREFIXES):
            changed[name] = None
    return changed


def run_one(
    clang_tidy: str, database: Path, source: str, cuda: bool, fix: bool
) -> tuple[str, str | None]:
    """Run clang-tidy on one TU; return its stdout and, if the run itself failed, why.

    clang-tidy exits non-zero for diagnostics too, so a failure of the run is a non-zero exit
    that printed no diagnostic (a crash, an unloadable database, a missing compile command), or
    any compile error.
    """
    command = [clang_tidy, "--quiet", f"-p={database}", str(ROOT / source)]
    if cuda:
        command.append(f"--checks={CUDA_DISABLED_CHECKS}")
    if fix:
        command.append("--fix")
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    rows = result.stdout.splitlines()
    if result.returncode != 0 and not any(DIAGNOSTIC.match(row) for row in rows):
        detail = result.stderr.strip() or result.stdout.strip() or "no output"
        return result.stdout, f"{source}: clang-tidy exited {result.returncode}: {detail}"
    # A compile error stops the analysis of the TU, wherever it lies; it must not be filtered
    # out with the unchanged lines.
    if error := next((row for row in rows if row.endswith("[clang-diagnostic-error]")), None):
        return result.stdout, f"{source}: compile error: {error}"
    return result.stdout, None


def split_diagnostics(
    output: str, lines: dict[str, set[int] | None] | None
) -> list[tuple[str, str]]:
    """Split clang-tidy output into diagnostic blocks, keeping only changed lines if given."""
    blocks: list[tuple[str, list[str]]] = []
    keep = False
    for line in output.splitlines():
        if diagnostic := DIAGNOSTIC.match(line):
            keep = in_scope(diagnostic["path"], int(diagnostic["line"]), lines)
            if keep:
                blocks.append((line, [line]))
        elif keep and blocks:
            blocks[-1][1].append(line)
    return [(head, "\n".join(body)) for head, body in blocks]


def in_scope(path: str, line: int, lines: dict[str, set[int] | None] | None) -> bool:
    """Project files only (not system or third-party headers), and changed lines if given."""
    relative = project_relative(Path(path))
    if relative is None:
        return False
    if lines is None:
        return True
    if relative not in lines:
        return False
    changed = lines[relative]
    return changed is None or line in changed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("-p", "--build-dir", type=Path, help="CMake tree with compile_commands")
    parser.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument(
        "--changed",
        nargs="?",
        const="",
        metavar="REF",
        help="report only lines changed since REF (default: origin/HEAD)",
    )
    parser.add_argument("--fix", action="store_true", help="apply clang-tidy fix-its")
    parser.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--changed-lines-stdin", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("files", nargs="*", help="source or header paths to check")
    args = parser.parse_args()

    if not args.inner and not in_container() and builder_running():
        forwarded = [argument for argument in sys.argv[1:] if argument != "--inner"]
        if args.changed is not None:
            # git runs on the host: the builder cannot read a worktree's repository.
            # The lines travel over stdin: a large diff exceeds the argument length limit.
            changed = changed_lines(args.changed or None)
            encoded = {name: None if v is None else sorted(v) for name, v in changed.items()}
            forwarded += ["--changed-lines-stdin"]
            stdin = json.dumps(encoded)
        else:
            stdin = None
        root = container_checkout_root()
        command = ["docker", "exec", "-i", "-w", str(root), BUILDER, "python3"]
        command += [str(root / "scripts" / "run-clang-tidy.py"), "--inner", *forwarded]
        return subprocess.run(command, input=stdin, text=True, check=False).returncode

    clang_tidy = find_clang_tidy()
    build = (args.build_dir or default_build_dir()).resolve()
    if not (build / "compile_commands.json").is_file():
        sys.exit(f"{build}/compile_commands.json not found; configure the CMake tree first")
    require_matching_tree(build)
    database = build / "clang-tidy"
    entries = translate_database(build, database)
    sources = set(entries)

    lines: dict[str, set[int] | None] | None = None
    if args.changed is not None:
        if args.changed_lines_stdin:
            lines = {
                name: None if v is None else set(v) for name, v in json.load(sys.stdin).items()
            }
        else:
            lines = changed_lines(args.changed or None)
        requested = set(lines)
    elif args.files:
        requested = {project_relative(Path(name)) or name for name in args.files}
    else:
        requested = sources
    headers = {name for name in requested if Path(name).suffix in HEADER_SUFFIXES}
    includers, headers_without_includer = header_includers(build, headers, sources)
    selected = sorted((requested & sources) | includers)
    # Files that nothing analyzes: a header no compiled TU includes, or a source missing from the
    # compile database, as with HIP-only files in a build without the helper. Under --changed
    # they are expected and only noted; a file named on the command line must be analyzed.
    candidates = (
        requested
        if args.files
        else {n for n in requested if Path(n).suffix in SOURCE_SUFFIXES | HEADER_SUFFIXES}
    )
    skipped = sorted(candidates - sources - (headers - headers_without_includer))
    if skipped:
        print(
            "clang-tidy: not analyzed (not in this build configuration): " + ", ".join(skipped),
            flush=True,
        )
    unanalyzed_request = bool(skipped) and args.changed is None
    if not selected:
        print("clang-tidy: no project translation units selected")
        return 1 if unanalyzed_request else 0

    print(f"clang-tidy {CLANG_TIDY_VERSION}: {len(selected)} translation units", flush=True)
    seen: set[str] = set()
    reported = 0
    failures: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [
            pool.submit(run_one, clang_tidy, db, s, s.endswith(".cu"), args.fix)
            for s in selected
            # Fix-its are applied from one configuration only: concurrent --fix runs of one
            # source would rewrite it from stale offsets.
            for db in (entries[s][:1] if args.fix else entries[s])
        ]
        for future in concurrent.futures.as_completed(futures):
            output, failure = future.result()
            if failure:
                failures.append(failure)
            for head, block in split_diagnostics(output, lines):
                if head in seen:
                    continue
                seen.add(head)
                reported += 1
                print(block, flush=True)
    for failure in failures:
        print(f"clang-tidy: run failed: {failure}", file=sys.stderr)
    print(f"clang-tidy: {reported} diagnostics, {len(failures)} failed runs")
    return 1 if reported or failures or unanalyzed_request else 0


if __name__ == "__main__":
    sys.exit(main())
