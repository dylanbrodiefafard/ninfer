"""Confined workspace and real tool execution for the synthetic coding-agent benchmark.

A Sandbox is a fresh copy of a fixture project in its own temporary directory. Its five tools
(read_file, list_dir, write_file, grep, run_tests) act only inside that directory:

- Paths are relative to the sandbox root. Absolute paths, `..` components, NUL bytes and any path
  whose resolved location (symbolic links followed) leaves the root are refused.
- read_file, write_file and grep bound their sizes; write_file bounds the file count and total
  bytes the agent can create.
- grep runs GNU grep without a shell (`grep -rnE -- PATTERN .`), which does not follow symbolic
  links, under a wall-clock timeout.
- Disk use inside the sandbox is bounded per file (RLIMIT_FSIZE), not in file count.
- run_tests runs the project's unittest suite in a child interpreter (`python3 -I -S -B`) whose
  bootstrap installs a PEP 578 audit hook before any project code is imported. The hook refuses
  sockets, subprocesses, exec/spawn/fork, signals to other processes, ctypes and writes,
  renames, deletions or permission changes outside the sandbox, and resource-limit changes. Before
  installing the hook the bootstrap sets CPU-time, address-space, file-size, open-file and
  core-dump limits on itself (in the child, not through preexec_fn, which is unsafe in the
  benchmark's multithreaded parent). The child runs with an empty environment apart from PATH,
  HOME, TMPDIR and locale, in its own session; the whole group is killed on timeout.

The audit hook contains accidental access by model-written test code; it is not a security
boundary against deliberately hostile native code. The benchmark's tasks are small synthetic
exercises over the fixture project, so the generated code has no legitimate reason to use any
refused operation.

Scoring restores the fixture's pristine test files before running the task's score modules, so
an agent that edits or deletes tests cannot pass by doing so.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent / "fixtures"

READ_LIMIT_BYTES = 64 * 1024
WRITE_LIMIT_BYTES = 128 * 1024
WRITE_TOTAL_LIMIT_BYTES = 2 * 1024 * 1024
WRITE_FILE_LIMIT = 64
LIST_LIMIT_ENTRIES = 200
GREP_LIMIT_BYTES = 16 * 1024
GREP_TIMEOUT_S = 10
TEST_TIMEOUT_S = 60
TEST_OUTPUT_LIMIT_BYTES = 12 * 1024
TEST_CPU_LIMIT_S = 60
TEST_MEMORY_LIMIT_BYTES = 2 * 1024 * 1024 * 1024
TEST_FILE_SIZE_LIMIT_BYTES = 32 * 1024 * 1024
TEST_OPEN_FILES_LIMIT = 256

# Tool declarations in the neutral form both protocols are built from: name, description and the
# JSON schema of the arguments.
TOOL_SPECS = [
    {
        "name": "read_file",
        "description": "Read a UTF-8 text file of the repository. Optional 1-based line range.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the repository root."},
                "start_line": {"type": "integer", "minimum": 1},
                "end_line": {"type": "integer", "minimum": 1},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_dir",
        "description": "List the entries of a repository directory (directories end with /).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Directory relative to the repository root; '.' is the root.",
                }
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "write_file",
        "description": "Create or overwrite a repository file with the given complete content.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the repository root."},
                "content": {"type": "string", "description": "The complete new file content."},
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
    },
    {
        "name": "grep",
        "description": "Search repository files for an extended regular expression; prints file:line:text.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "glob": {
                    "type": "string",
                    "description": "Optional file-name glob such as '*.py'.",
                },
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_tests",
        "description": "Run the repository's unittest suite, or one test module such as 'tests.test_lru'.",
        "parameters": {
            "type": "object",
            "properties": {"module": {"type": "string"}},
            "additionalProperties": False,
        },
    },
]
TOOL_SCHEMAS = {spec["name"]: spec["parameters"] for spec in TOOL_SPECS}

# Runs in the child interpreter before unittest. argv: the writable sandbox root, the repository
# (the working directory and first import path), the five resource limits (CPU seconds,
# address-space bytes, file-size bytes, open files, core bytes) and then the unittest arguments.
# PATH_EVENTS maps each path-taking audit event to the indices of its path arguments that must
# stay inside the sandbox root; reads outside it (the standard library) remain allowed.
_TEST_BOOTSTRAP = r"""
import os, resource, sys
import unittest
root = os.path.realpath(sys.argv[1])
# Appended after the standard library and after unittest is imported, so a repository file
# named like a standard module (unittest.py) cannot replace the runner.
sys.path.append(os.path.realpath(sys.argv[2]))
limits = [int(value) for value in sys.argv[3:8]]
for kind, value in zip((resource.RLIMIT_CPU, resource.RLIMIT_AS, resource.RLIMIT_FSIZE,
                        resource.RLIMIT_NOFILE, resource.RLIMIT_CORE), limits):
    resource.setrlimit(kind, (value, value))
sys.argv = ["unittest"] + sys.argv[8:]
sys.dont_write_bytecode = True
DENIED = ("socket.", "subprocess.", "os.system", "os.exec", "os.posix_spawn", "os.spawn",
          "os.fork", "os.forkpty", "os.kill", "os.killpg", "os.setuid", "os.setgid", "ctypes.",
          "resource.", "pty.", "webbrowser.", "urllib.", "ftplib.", "smtplib.", "http.",
          "telnetlib.")
PATH_EVENTS = {"os.remove": (0,), "os.rmdir": (0,), "os.rename": (0, 1), "os.chmod": (0,),
               "os.chown": (0,), "os.link": (0, 1), "os.symlink": (0, 1), "os.truncate": (0,),
               "os.mkdir": (0,), "os.utime": (0,), "os.chflags": (0,), "os.setxattr": (0,),
               "os.removexattr": (0,), "shutil.rmtree": (0,), "shutil.copyfile": (1,),
               "shutil.copytree": (1,), "shutil.move": (0, 1)}
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
def inside(path):
    if isinstance(path, int):
        return True
    resolved = os.path.realpath(os.fsdecode(path))
    return resolved in (root, os.devnull) or resolved.startswith(root + os.sep)
def hook(event, args):
    if event.startswith(DENIED):
        raise PermissionError(f"sandbox: {event} is not allowed")
    if event == "open":
        path, mode, flags = args
        writes = (mode is not None and any(c in mode for c in "wax+")) or bool(flags & WRITE_FLAGS)
        if writes and not inside(path):
            raise PermissionError(f"sandbox: write outside the repository: {path!r}")
    elif event in PATH_EVENTS:
        for index in PATH_EVENTS[event]:
            path = args[index]
            if path is not None and not inside(path):
                raise PermissionError(f"sandbox: {event} outside the repository: {path!r}")
sys.addaudithook(hook)
unittest.main(module=None)
"""


class ToolError(Exception):
    """A refused or failed tool call; its message is returned to the model as the tool result."""


@dataclass(frozen=True)
class TestRun:
    passed: bool
    timed_out: bool
    output: str


def load_tasks(path: Path | None = None) -> tuple[Path, list[dict]]:
    """Return (fixture project directory, task list) from the agent task fixture."""
    path = path or FIXTURES / "agent_tasks.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    return path.parent / document["project"], document["tasks"]


def _truncate(text: str, limit: int) -> str:
    data = text.encode("utf-8", errors="replace")
    if len(data) <= limit:
        return text
    return data[:limit].decode("utf-8", errors="ignore") + f"\n[truncated to {limit} bytes]"


class Sandbox:
    """A temporary copy of the fixture project with one task's starting edits applied."""

    def __init__(self, project: Path, task: dict, parent: Path) -> None:
        parent.mkdir(parents=True, exist_ok=True)
        self.project = project
        self.task = task
        self.root = Path(tempfile.mkdtemp(prefix=f"{task['id']}-", dir=parent)).resolve()
        shutil.copytree(project, self.root / "repo", symlinks=False)
        self.repo = self.root / "repo"
        self.tmp = self.root / "tmp"
        self.tmp.mkdir()
        self.written_files: set[str] = set()
        self.written_bytes = 0
        for edit in task["edits"]:
            target = self.repo / edit["path"]
            text = target.read_text(encoding="utf-8")
            if text.count(edit["old"]) != 1:
                raise ValueError(f"task {task['id']}: edit does not match {edit['path']} once")
            target.write_text(text.replace(edit["old"], edit["new"]), encoding="utf-8")

    def remove(self) -> None:
        shutil.rmtree(self.root)

    def resolve(self, relative: object, *, must_exist: bool = True) -> Path:
        """The confined absolute path of a model-supplied relative path, or ToolError."""
        if not isinstance(relative, str) or not relative or "\0" in relative:
            raise ToolError("path must be a non-empty relative path")
        if os.path.isabs(relative) or relative.startswith("~"):
            raise ToolError("path must be relative to the repository root")
        if ".." in Path(relative).parts:
            raise ToolError("path must not contain '..'")
        candidate = (self.repo / relative).resolve()
        if candidate != self.repo and self.repo not in candidate.parents:
            raise ToolError("path leaves the repository")
        if must_exist and not candidate.exists():
            raise ToolError(f"no such file or directory: {relative}")
        return candidate

    def call(self, name: str, arguments: dict) -> str:
        """Execute one schema-valid tool call; returns its text result.

        Every failure becomes an `error: ...` result for the model, as a real agent reports it:
        refusals (ToolError) and the operating-system or encoding errors that model-chosen paths
        and contents can raise (a path through a file, an embedded NUL, a lone surrogate).
        """
        try:
            if name == "read_file":
                return self.read_file(**arguments)
            if name == "list_dir":
                return self.list_dir(**arguments)
            if name == "write_file":
                return self.write_file(**arguments)
            if name == "grep":
                return self.grep(**arguments)
            if name == "run_tests":
                return self.run_tests(**arguments).output
        except (ToolError, OSError, ValueError) as error:
            return f"error: {error}"
        return f"error: unknown tool {name}"

    def read_file(
        self, path: str, start_line: int | None = None, end_line: int | None = None
    ) -> str:
        target = self.resolve(path)
        if not target.is_file():
            raise ToolError(f"not a file: {path}")
        if target.stat().st_size > 4 * READ_LIMIT_BYTES:
            raise ToolError("file too large to read")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        first = (start_line or 1) - 1
        last = end_line or len(lines)
        numbered = [
            f"{index + 1:4d}  {line}" for index, line in enumerate(lines[first:last], first)
        ]
        return _truncate("\n".join(numbered) if numbered else "(empty range)", READ_LIMIT_BYTES)

    def list_dir(self, path: str) -> str:
        target = self.resolve(path)
        if not target.is_dir():
            raise ToolError(f"not a directory: {path}")
        entries = sorted(
            entry.name + ("/" if entry.is_dir() else "")
            for entry in target.iterdir()
            if entry.name != "__pycache__"
        )
        if len(entries) > LIST_LIMIT_ENTRIES:
            entries = [*entries[:LIST_LIMIT_ENTRIES], f"[{len(entries)} entries, truncated]"]
        return "\n".join(entries) if entries else "(empty directory)"

    def write_file(self, path: str, content: str) -> str:
        target = self.resolve(path, must_exist=False)
        data = content.encode("utf-8")
        if len(data) > WRITE_LIMIT_BYTES:
            raise ToolError(f"content exceeds {WRITE_LIMIT_BYTES} bytes")
        if self.written_bytes + len(data) > WRITE_TOTAL_LIMIT_BYTES:
            raise ToolError("total written bytes exceed the sandbox budget")
        if target.is_dir():
            raise ToolError(f"is a directory: {path}")
        # target is fully resolved inside the repository, so every missing parent created here
        # is inside it too.
        key = str(target.relative_to(self.repo))
        if key not in self.written_files and len(self.written_files) >= WRITE_FILE_LIMIT:
            raise ToolError("too many files written")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        self.written_files.add(key)
        self.written_bytes += len(data)
        return f"wrote {len(data)} bytes to {path}"

    def grep(self, pattern: str, glob: str | None = None) -> str:
        if not pattern or len(pattern) > 512:
            raise ToolError("pattern must have 1..512 characters")
        command = ["grep", "-rnIE", "--exclude-dir=__pycache__"]
        if glob is not None:
            if not glob or "/" in glob or len(glob) > 128:
                raise ToolError("glob must be a file-name pattern")
            command.append(f"--include={glob}")
        command += ["--", pattern, "."]
        try:
            result = subprocess.run(
                command,
                cwd=self.repo,
                capture_output=True,
                timeout=GREP_TIMEOUT_S,
                env={"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8"},
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise ToolError("grep timed out") from error
        if result.returncode == 1:
            return "(no matches)"
        if result.returncode != 0:
            raise ToolError(result.stderr.decode("utf-8", errors="replace").strip()[:500])
        text = result.stdout.decode("utf-8", errors="replace").replace("\n./", "\n")
        return _truncate(text.removeprefix("./").rstrip("\n"), GREP_LIMIT_BYTES)

    def run_tests(self, module: str | None = None) -> TestRun:
        if module is not None and (
            not module or not all(part.isidentifier() for part in module.split("."))
        ):
            raise ToolError("module must be a dotted module name such as tests.test_lru")
        args = [module] if module else ["discover", "-s", "tests", "-t", "."]
        return self._unittest(args)

    def score(self) -> TestRun:
        """Restore the pristine test files, then run the task's score modules."""
        pristine = self.project / "tests"
        tests = self.repo / "tests"
        if tests.is_symlink() or (tests.exists() and not tests.is_dir()):
            tests.unlink()
        tests.mkdir(exist_ok=True)
        for source in pristine.iterdir():
            if source.is_file():
                destination = tests / source.name
                # Whatever the agent left at a pristine test path (a directory, a symbolic
                # link) is removed; neither rmtree nor unlink follows a link out of the sandbox.
                if destination.is_dir() and not destination.is_symlink():
                    shutil.rmtree(destination)
                elif destination.is_symlink():
                    destination.unlink()
                shutil.copyfile(source, destination)
        return self._unittest(["-v", *self.task["score"]])

    def _unittest(self, args: list[str]) -> TestRun:
        command = [
            sys.executable,
            *("-I", "-S", "-B", "-c", _TEST_BOOTSTRAP),
            str(self.root),
            str(self.repo),
            *(
                str(limit)
                for limit in (
                    TEST_CPU_LIMIT_S,
                    TEST_MEMORY_LIMIT_BYTES,
                    TEST_FILE_SIZE_LIMIT_BYTES,
                    TEST_OPEN_FILES_LIMIT,
                    0,
                )
            ),
            *args,
        ]
        environment = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.tmp),
            "TMPDIR": str(self.tmp),
            "LC_ALL": "C.UTF-8",
        }
        # The output goes to a file outside the repository, so a runaway print loop is bounded
        # by RLIMIT_FSIZE instead of filling the parent's memory; only its tail is read back.
        log = self.root / "test-output.log"
        with (
            log.open("wb") as sink,
            subprocess.Popen(
                command,
                cwd=self.repo,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=sink,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            ) as child,
        ):
            try:
                child.wait(timeout=TEST_TIMEOUT_S)
                timed_out = False
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                timed_out = True
        with log.open("rb") as source:
            source.seek(max(0, log.stat().st_size - TEST_OUTPUT_LIMIT_BYTES))
            text = source.read().decode("utf-8", errors="replace")
        if timed_out:
            text += f"\n[test run killed after {TEST_TIMEOUT_S} s]"
        return TestRun(
            passed=child.returncode == 0 and not timed_out,
            timed_out=timed_out,
            output=text,
        )
