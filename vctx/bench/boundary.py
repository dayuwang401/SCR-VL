"""Which files each track may change. Anything else is SHARED and goes in a separate PR (see AGENTS.md)."""
import subprocess

EDIT_OWNS = ("vctx/edit/", "tests/edit/", "docs/edit/")
INFRA_OWNS = ("vctx/infra/", "vctx/engine.py", "vctx/engine3.py", "vctx/kvops.py", "vctx/positions.py",
              "vctx/vitcache.py", "tests/infra/", "tests/test_correctness.py", "docs/infra/")
ALWAYS_OK = ("results/runs/",)


def classify(path):
    if path.startswith(ALWAYS_OK):
        return "results"
    if path.startswith(EDIT_OWNS):
        return "edit"
    if path.startswith(INFRA_OWNS):
        return "infra"
    return "shared"


def violations(track, paths):
    """Files outside the track's own area (shared files and the other track's files)."""
    return [p for p in paths if classify(p) not in (track, "results")]


def changed_files(base="origin/main", cwd=None):
    out = subprocess.check_output(["git", "diff", "--name-only", base], cwd=cwd, text=True)
    out += subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard"], cwd=cwd, text=True)
    return sorted(set(filter(None, out.split("\n"))))
