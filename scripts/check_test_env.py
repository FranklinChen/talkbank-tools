#!/usr/bin/env python3
"""Fail when a Python test reads, sets or passes on an environment variable.

Franklin, 2026-12-09: "Permanently ban use of env var in tests." This is the
Python half of the ban; `cargo run -p xtask -- lint-test-env` is the Rust
half, and its module documentation gives the reasons. Both share
`test-env-baseline.tsv`; this script owns its `.py` entries and leaves the
`.rs` ones alone.

Test code is every tracked `.py` file under a `tests/` directory, named
`test_*.py` or `*_test.py`, or named `conftest.py`. The files are parsed with
`ast`, so comments and strings never match. A use is:

- `os.environ`, `os.getenv`, `os.putenv`, `os.unsetenv`, `os.environb`, by
  any spelling (`from os import environ` counts at the import);
- `monkeypatch.setenv(...)` or `.delenv(...)`;
- an `env=` keyword on any call (a child process's environment).

Usage: check_test_env.py [--shrink | --init] <repo-root>

`--init` wrote the first baseline and refuses once it holds a `.py` entry.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePosixPath

BASELINE = "test-env-baseline.tsv"
OS_ENV_NAMES = frozenset({"environ", "environb", "getenv", "putenv", "unsetenv"})
MONKEYPATCH_ENV_METHODS = frozenset({"setenv", "delenv"})


class Mode(Enum):
    """What a run is asked to do."""

    CHECK = "check"
    SHRINK = "shrink"
    INIT = "init"


@dataclass(frozen=True)
class Offence:
    """One environment use in test code."""

    line: int
    what: str


def is_test_file(path: PurePosixPath) -> bool:
    """Whether a repository-relative `.py` path is test code."""
    name = path.name
    return (
        "tests" in path.parts[:-1]
        or name == "conftest.py"
        or name.startswith("test_")
        or name.endswith("_test.py")
    )


def offences_in(source: str) -> list[Offence]:
    """Every environment use in one file's source."""
    found: list[Offence] = []
    for node in ast.walk(ast.parse(source)):
        match node:
            case ast.Attribute(value=ast.Name(id="os"), attr=attr) if (
                attr in OS_ENV_NAMES
            ):
                found.append(Offence(node.lineno, f"os.{attr}"))
            case ast.ImportFrom(module="os", names=names):
                found.extend(
                    Offence(node.lineno, f"imports os.{alias.name}")
                    for alias in names
                    if alias.name in OS_ENV_NAMES
                )
            case ast.Call(func=ast.Attribute(attr=attr)) if (
                attr in MONKEYPATCH_ENV_METHODS
            ):
                found.append(Offence(node.lineno, f".{attr}(...)"))
            case ast.Call(keywords=keywords):
                found.extend(
                    Offence(node.lineno, "env= sets a child process's environment")
                    for keyword in keywords
                    if keyword.arg == "env"
                )
            case _:
                pass
    return sorted(found, key=lambda offence: offence.line)


def scan(root: Path) -> dict[str, list[Offence]]:
    """Environment uses in every tracked Python test file, by repository path."""
    listed = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "*.py"],
        check=True,
        capture_output=True,
    ).stdout.decode()
    found: dict[str, list[Offence]] = {}
    for name in sorted(filter(None, listed.split("\0"))):
        path = PurePosixPath(name)
        if not is_test_file(path):
            continue
        offences = offences_in((root / name).read_text(encoding="utf-8"))
        if offences:
            found[name] = offences
    return found


def read_baseline(path: Path) -> dict[str, int]:
    """The baseline's `.py` entries: path to allowed count."""
    entries: dict[str, int] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        name, sep, count = line.partition("\t")
        if not sep:
            raise SystemExit(f"{BASELINE}:{number}: expected <path>\\t<count>")
        if name.endswith(".py"):
            entries[name] = int(count)
    return entries


def check(found: dict[str, list[Offence]], baseline: dict[str, int]) -> int:
    """Report uses beyond the baseline and stale entries; return the exit code."""
    failures: list[str] = []
    for name, offences in found.items():
        allowed = baseline.get(name, 0)
        if len(offences) > allowed:
            failures.append(
                f"{name}: {len(offences)} environment use(s) in test code, {allowed} grandfathered:"
            )
            failures.extend(f"    {name}:{o.line}: {o.what}" for o in offences)
    for name, allowed in baseline.items():
        count = len(found.get(name, []))
        if count < allowed:
            failures.append(
                f"{BASELINE}: {name} allows {allowed} but has {count}; "
                "run scripts/check_test_env.py --shrink ."
            )
    if not failures:
        total = sum(len(offences) for offences in found.values())
        print(
            f"check_test_env: {total} grandfathered environment use(s) "
            f"in {len(found)} Python test file(s); none new"
        )
        return 0
    for failure in failures:
        print(failure, file=sys.stderr)
    print(
        "check_test_env: tests never read, set or pass on environment variables. Build typed "
        'configuration or pass a typed double instead (workspace test rubric, "Banned in tests").',
        file=sys.stderr,
    )
    return 1


def shrink(
    found: dict[str, list[Offence]], baseline: dict[str, int], path: Path
) -> int:
    """Lower each `.py` entry to its file's count; refuse to raise one."""
    for name, offences in found.items():
        allowed = baseline.get(name, 0)
        if len(offences) > allowed:
            print(
                f"{name}: {len(offences)} uses exceed the {allowed} grandfathered; "
                "--shrink never raises an entry",
                file=sys.stderr,
            )
            return 1
    lines = path.read_text(encoding="utf-8").splitlines()
    comments = [line for line in lines if not line or line.startswith("#")]
    rust = [
        line
        for line in lines
        if line and not line.startswith("#") and not line.split("\t")[0].endswith(".py")
    ]
    python = [f"{name}\t{len(offences)}" for name, offences in found.items()]
    path.write_text(
        "\n".join([*comments, *sorted([*rust, *python])]) + "\n", encoding="utf-8"
    )
    print("check_test_env: baseline written")
    return 0


def main(argv: list[str]) -> int:
    match argv:
        case ["--shrink", root]:
            mode, root_path = Mode.SHRINK, Path(root)
        case ["--init", root]:
            mode, root_path = Mode.INIT, Path(root)
        case [root]:
            mode, root_path = Mode.CHECK, Path(root)
        case _:
            print(
                "usage: check_test_env.py [--shrink | --init] <repo-root>",
                file=sys.stderr,
            )
            return 2
    found = scan(root_path)
    baseline_path = root_path / BASELINE
    baseline = read_baseline(baseline_path)
    match mode:
        case Mode.CHECK:
            return check(found, baseline)
        case Mode.SHRINK:
            return shrink(found, baseline, baseline_path)
        case Mode.INIT if not baseline:
            return shrink(
                found, {name: len(o) for name, o in found.items()}, baseline_path
            )
        case Mode.INIT:
            print(
                "check_test_env --init: the baseline already has Python entries; it only shrinks",
                file=sys.stderr,
            )
            return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
