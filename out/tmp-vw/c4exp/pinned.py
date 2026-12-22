"""Load replay sources directly and bind the receipt to the bytes Python compiles."""

import hashlib
import importlib
import importlib.util
import subprocess
import sys
import sysconfig
from importlib.machinery import PathFinder, SourceFileLoader
from pathlib import Path


class PinnedLoader(SourceFileLoader):
    def __init__(self, name, path, sources):
        super().__init__(name, path)
        self.sources = sources

    def get_code(self, _fullname):
        # Never consult a .pyc, including a valid cache for a same-size source edit.
        return self.source_to_code(self.sources.read(Path(self.path)), self.path)

    def get_source(self, _fullname):
        return importlib.util.decode_source(self.sources.read(Path(self.path)))


class Sources:
    def __init__(self, roots):
        self.roots = roots
        self.dependencies = {
            Path(sysconfig.get_path(name)).resolve() for name in ("purelib", "platlib")
        }
        self.files = {}

    def read(self, path):
        path = path.resolve()
        if path not in self.files:
            self.files[path] = path.read_bytes()
        return self.files[path]

    def find_spec(self, fullname, path=None, target=None):
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or not spec.has_location:
            return spec
        origin = Path(spec.origin).resolve()
        if any(origin.is_relative_to(root) for root in self.dependencies) or not any(
            origin.is_relative_to(root) for root in self.roots
        ):
            return spec
        if isinstance(spec.loader, SourceFileLoader):
            spec.loader = PinnedLoader(fullname, spec.origin, self)
        elif origin.suffix == ".pyc":
            raise ImportError(f"C4 project module has no source loader: {origin}")
        return spec

    # importlib.metadata asks the installed finder for distributions. Without this, entry-point
    # lookups come back empty and Triton finds no backend.
    find_distributions = staticmethod(PathFinder.find_distributions)
    invalidate_caches = staticmethod(PathFinder.invalidate_caches)

    def digests(self):
        return {
            str(path): hashlib.sha256(data).hexdigest() for path, data in sorted(self.files.items())
        }


def run(entry, entry_bytes):
    harness = entry.parents[3]
    worktrees = harness.parent
    roots = (
        harness,
        worktrees / "deepseek-1214-max-c2",
        worktrees / "deepseek-1214-measure",
        worktrees.parent / "tmp-1214/llama.cpp",
    )
    commits = {
        str(root): subprocess.check_output(
            ["git", "-C", root, "rev-parse", "HEAD"], text=True
        ).strip()
        for root in roots
    }
    sources = Sources(roots)
    sources.files[entry] = entry_bytes
    sys.path[0] = str(entry.parent)
    sys.meta_path[sys.meta_path.index(PathFinder)] = sources
    importlib.import_module("replay").main(commits, sources)
