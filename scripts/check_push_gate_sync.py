#!/usr/bin/env python3
"""Fail if the receipt-producing local gate does not cover CI's named targets.

scripts/gate.sh runs the former pre-push checks before a push begins. The hook
then verifies its receipt against every actual pushed tree. This checker follows
make targets transitively from the gate script, so moving verification out of
the hook does not weaken CI coverage. Platform and wheel-only exemptions remain
explicit below. The receipt protocol is tested by make gate-receipts-test.

Usage: python3 scripts/check_push_gate_sync.py
"""

from __future__ import annotations

import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parents[1]
GATE = REPO / "scripts" / "gate.sh"
MAKEFILE = REPO / "Makefile"
PYTEST_INI = REPO / "pytest.ini"
WORKFLOWS = REPO / ".github" / "workflows"
#: The make target that runs CI's Clippy for CI's own target (x86_64 Linux).
CROSS_LINT = "lint-cross-linux"
#: Targets that build a file the Rust compile itself reads, with what reads it.
#: The gate must run each one before its first step that reaches a cargo
#: command. A name check alone cannot see this: the dashboard build was once
#: exempt here as "not a correctness gate", while the default `embed-dashboard`
#: feature cannot compile without its output, and a stale `frontend/dist` in
#: every long-lived checkout hid that until a clean worktree's gate failed
#: (2026-12-04).
COMPILE_INPUTS: dict[str, str] = {
    "batchalign-dashboard-build": (
        "the default embed-dashboard feature compiles frontend/dist into the "
        "server (include_dir! in crates/batchalign/src/routes/dashboard.rs), "
        "and the desktop app's Tauri frontendDist compiles it in too"
    ),
}


@dataclass(frozen=True)
class HookExemption:
    """A CI target the local hook may skip for the stated reason."""

    reason: str


@dataclass(frozen=True)
class RecipeInvariantExemption:
    """A delegated build needs both its recipe and reached contract tests."""

    reason: str
    required_recipe_prefix: str
    required_gate_target: str


Exemption = HookExemption | RecipeInvariantExemption


#: Targets a workflow may run that the hook is not expected to.
#:
#: Each needs a REASON, because an unexplained exemption is how the drift
#: starts again. Keep this list short; if it grows, the hook is the thing that
#: should change.
#:
#: This list is also the honest statement of what a green hook does NOT prove.
#: Everything here is covered only once CI runs, which is why anything touching
#: these areas goes to a branch first (docs/contributing/pushing.md).
EXEMPT: dict[str, Exemption] = {
    # Runs in its own workflow job with its own Linux toolchain setup; the hook
    # covers the Rust side that can fail from committed content.
    "batchalign-build-pyo3": HookExemption("separate job with its own toolchain setup"),
    # Everything below needs `batchalign-python-prepare`, i.e. a maturin release
    # wheel built and installed into the dev environment. That is minutes, so
    # putting it in the hook would recreate the pressure that produced the
    # hand-written subset the hook used to be. The SOURCE-only half of the
    # Python gate (`batchalign-lint-python-source`) is deliberately split out
    # and IS in the hook.
    "batchalign-ci-python": HookExemption("needs a built wheel; minutes, not seconds"),
    "batchalign-lint-python": HookExemption(
        "needs a built wheel; use -source in the hook"
    ),
    # Its mypy half is NOT exempt: it is `batchalign-typecheck-python-source`,
    # which the gate runs. This was exempted whole as "mypy against the
    # install", which was false (mypy reads stubs/, mypy.ini `mypy_path`), and
    # a stub missing a new PyO3 function reached main through it on 2026-10-21.
    "batchalign-typecheck-python": HookExemption(
        "its prerequisite builds the wheel; the mypy half runs in the gate"
    ),
    "batchalign-test-python": HookExemption("needs a built wheel"),
    "batchalign-python-prepare": HookExemption("builds the wheel these depend on"),
    "batchalign-build-wheel": RecipeInvariantExemption(
        "producer-owned release build, exercised by the workflow contract deck",
        required_recipe_prefix=(
            "uv run --frozen --only-dev python -m scripts.build_python_extension wheel-release"
        ),
        required_gate_target="batchalign-dev-workflow-test",
    ),
    "batchalign-build-ci-wheel": HookExemption(
        "CI-only wheel requires the same-commit binary artifact"
    ),
    # NOT here any more: `batchalign-ipc-schema-check`. It was exempt for
    # "needs the built binary", which is true in isolation and irrelevant in
    # the hook, where `batchalign-ci-rust` has already built it and the check
    # costs 0 s. It is in the hook now, after a docstring edit regenerated six
    # IPC schemas and CI caught what every local gate had passed.
    #
    # Drift checks against generated artifacts that need the built binary or the
    # npm-installed frontend, and run in their own jobs with that setup.
    # NARROWED 2026-08-27. Only the `npx openapi-typesafe` half needs npm.
    # The `openapi.json` half reuses the current development binary and is in
    # the hook as
    # `batchalign-dashboard-schema-check`; a stale openapi.json reached main
    # through this exemption, the same way `batchalign-ipc-schema-check` did
    # before it was un-exempted above.
    "batchalign-dashboard-api-check": HookExemption(
        "TypeScript half needs the npm-installed frontend"
    ),
    "batchalign-runtime-check": HookExemption("runs in the wheel-installed job"),
}


#: Commands that VERIFY something. A workflow step that runs one directly,
#: instead of through a make target, is invisible to the target comparison in
#: `main`, so the gate can silently cover less than CI. That happened with
#: ruff (2026-08-14) and then with mypy (2026-10-21), each fixed by moving one
#: step into a target while the next raw step sat below it. This rule closes
#: the class: a raw verifier is refused unless `RAW_VERIFIERS` names it, with
#: its reason, by its exact command text.
VERIFIER_PROGRAMS = frozenset(
    {
        "mypy",
        "stubtest",
        "pytest",
        "ruff",
        "shellcheck",
        "actionlint",
        "lychee",
        "unittest",
    }
)
#: Subcommands that verify, for programs whose other subcommands build or run.
VERIFIER_SUBCOMMANDS = {
    "cargo": frozenset({"test", "clippy", "fmt", "llvm-cov", "deny", "nextest"}),
    "mdbook": frozenset({"test"}),
}


#: The wrapper every CI test command runs under: no model caches, no network
#: (see the script's header). A launcher, like `sudo`.
NO_MODEL_DOWNLOADS = "scripts/no-model-downloads.sh"


def launched_words(command: str) -> list[str]:
    """A command line's words from the program it runs onward.

    Drops what only launches another program: leading `VAR=value`
    assignments, the no-model-downloads wrapper, `sudo`, `uv run` (with its
    options) and `python -m`. The wrapper runs its arguments as a command, so
    `scripts/no-model-downloads.sh cargo test` is a `cargo test`, never a
    repository script standing in for one.
    """
    try:
        words = shlex.split(command, comments=True)
    except ValueError:
        return []
    while words and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", words[0]):
        words.pop(0)
    if words and words[0].removeprefix("./") == NO_MODEL_DOWNLOADS:
        words.pop(0)
    if words[:1] == ["sudo"]:
        words.pop(0)
    if words[:2] == ["uv", "run"]:
        words = words[2:]
        while words and words[0].startswith("-"):
            words.pop(0)
    if len(words) >= 3 and re.fullmatch(r"python3?", words[0]) and words[1] == "-m":
        words = words[2:]
    return words


def invoked_program(command: str) -> tuple[str, str | None]:
    """The program a command line runs, and its first argument.

    A word inside an argument (a download URL, an install path) is not the
    program.
    """
    words = launched_words(command)
    if not words:
        return ("", None)
    program = words[0].rsplit("/", 1)[-1].split(".", 1)[0]
    return (program, words[1] if len(words) > 1 else None)


#: Interpreters whose first argument is the program they run.
SCRIPT_INTERPRETERS = frozenset({"bash", "sh", "python", "python3"})

#: The product. Running it in CI checks it, except `serve`, which starts the
#: fixture a later step checks.
PRODUCT = "batchalign3"
PRODUCT_FIXTURE_SUBCOMMANDS = frozenset({"serve"})


def runs_repository_script(command: str) -> bool:
    """Does this command line run a script that lives in this repository?

    A repository script is code we own, so CI running it is a check unless
    the script is declared otherwise. Only `scripts/check_*` used to count,
    which let `bash scripts/run_react_dashboard_smoke.sh`, the whole
    Playwright dashboard suite, sit outside both the gate and EXEMPT.
    """
    words = launched_words(command)
    if not words:
        return False
    program = words[0]
    if program.rsplit("/", 1)[-1] in SCRIPT_INTERPRETERS and len(words) > 1:
        program = words[1]
    # `python -m scripts.x` leaves the module name as the program.
    return re.search(r"(^|/)scripts/", program) is not None or program.startswith(
        "scripts."
    )


def is_verifier(command: str) -> bool:
    """Does this command line run a check, rather than set one up?"""
    program, first = invoked_program(command)
    if program in VERIFIER_PROGRAMS:
        return True
    if program == PRODUCT and first not in PRODUCT_FIXTURE_SUBCOMMANDS:
        return True
    if runs_repository_script(command):
        return True
    if first is not None and first in VERIFIER_SUBCOMMANDS.get(program, ()):
        return True
    words = command.split()
    return "--check" in words or any(
        re.search(r"(^|/)scripts/check_\w+", word) for word in words
    )


#: Raw verifier commands a push-triggered workflow may run, by exact text,
#: each with the reason it is not a make target the gate reaches.
RAW_VERIFIERS: dict[str, HookExemption] = {
    "scripts/no-model-downloads.sh uv run --no-sync pytest --cov=batchalign "
    "--cov-report=lcov:lcov-python.info "
    "batchalign --disable-pytest-warnings": (
        HookExemption("coverage measurement of the same Python suite")
    ),
    "scripts/no-model-downloads.sh cargo llvm-cov --no-fail-fast --workspace --exclude "
    "batchalign-dashboard-desktop --locked --lcov --output-path "
    "lcov-rust-workspace.info": HookExemption(
        "coverage measurement of the Rust suites the gate runs"
    ),
    "shellcheck --version": HookExemption(
        "prints the installed version; make lint-shell is the check"
    ),
    "batchalign3 --help": HookExemption(
        "smoke of the tool installed from the CI or release wheel, which only "
        "CI builds; the gate starts its own binary in batchalign-server-smoke"
    ),
    "batchalign3 version": HookExemption(
        "smoke of the tool installed from the CI or release wheel, which only "
        "CI builds; the gate starts its own binary in batchalign-server-smoke"
    ),
}


def run_commands(text: str) -> list[str]:
    """Every command line a workflow's `run:` steps execute.

    A one-line `run: cmd` gives one command; a `run: |` block gives each of
    its non-blank, non-comment lines. Heredoc bodies are data, not commands,
    and are skipped. Read as text for the same reason as `is_push_triggered`.
    """
    commands: list[str] = []
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        match = re.match(r"^(\s*)(?:- )?run:\s*(.*)$", lines[index])
        index += 1
        if match is None:
            continue
        indent, value = len(match.group(1)), match.group(2).strip()
        if value not in {"|", ">", "|-", ">-"}:
            commands.append(value)
            continue
        heredoc_end: str | None = None
        while index < len(lines):
            line = lines[index]
            if line.strip() and len(line) - len(line.lstrip()) <= indent:
                break
            index += 1
            command = line.strip()
            if heredoc_end is not None:
                if command == heredoc_end:
                    heredoc_end = None
                continue
            if not command or command.startswith("#"):
                continue
            heredoc = re.search(r"<<-?\s*['\"]?(\w+)['\"]?", command)
            if heredoc:
                heredoc_end = heredoc.group(1)
            commands.append(command)
    return commands


def raw_verifiers(text: str) -> list[str]:
    """Commands in `text` that run a verifier directly, not via make."""
    return [
        command
        for command in run_commands(text)
        if not make_targets(command) and is_verifier(command)
    ]


def make_targets(text: str) -> set[str]:
    """Read direct make commands, including YAML run lines and env assignments.

    This deliberately handles the repository's direct-command convention, not
    arbitrary shell execution. Quoted prose and comments confer no coverage.
    """
    return set(make_target_sequence(text))


def make_target_sequence(text: str) -> list[str]:
    """The make targets `text` invokes, in the order it invokes them.

    The order matters where one step builds what a later step compiles (see
    `COMPILE_INPUTS`); `make_targets` is this list as a set.
    """
    targets: list[str] = []
    for line in text.splitlines():
        command = line.strip().removeprefix("run:").strip().lstrip("@")
        command = command.replace("$(MAKE)", "make")
        try:
            words = shlex.split(command, comments=True)
        except ValueError:
            continue  # YAML prose and continued shell lines are not commands.
        while words and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", words[0]):
            words.pop(0)
        if not words or words.pop(0) != "make":
            continue
        for word in words:
            if word in {";", "&&", "||", "|"}:
                break
            if re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", word):
                targets.append(word)
    return targets


def _is_comment(line: str) -> bool:
    """Whether a Makefile, recipe, or shell line is wholly a comment."""
    stripped = line.strip()
    if stripped.startswith("@#"):
        return True
    return stripped.startswith("#")


class Uncovered(NamedTuple):
    """A gate CI runs on a push that the gate does not reach.

    Named rather than a bare pair because both fields are strings and the
    reporting loop had them in scope beside a `Path` of the same name.
    """

    workflow: str
    target: str


@dataclass(frozen=True)
class Recipe:
    """Keep prerequisite evidence separate from executable recipe text."""

    prerequisites: frozenset[str]
    commands: tuple[str, ...]


def makefile_recipes(text: str | None = None) -> dict[str, Recipe]:
    """Parse this Makefile's single-target rules and direct prerequisites."""
    recipes: dict[str, Recipe] = {}
    current: str | None = None
    if text is None:
        text = MAKEFILE.read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.startswith("\t"):
            if current is not None:
                recipe = recipes[current]
                recipes[current] = Recipe(
                    recipe.prerequisites,
                    (*recipe.commands, line.strip().lstrip("@")),
                )
            continue
        match = re.match(r"^([A-Za-z0-9_][A-Za-z0-9_.-]*)\s*:(?!=)", line)
        current = match.group(1) if match else None
        if current is not None:
            prerequisites = line.partition(":")[2].partition("#")[0].split()
            previous = recipes.get(current, Recipe(frozenset(), ()))
            recipes[current] = Recipe(
                previous.prerequisites | frozenset(prerequisites), previous.commands
            )
    return recipes


def reachable(roots: set[str], recipes: dict[str, Recipe]) -> set[str]:
    """Every target reached from `roots`, following recipes and prerequisites.

    A prerequisite is named bare (`foo: bar`) while a recursive call is written
    `$(MAKE) bar`, and `make_targets` only sees the latter, so prerequisites are
    folded in from the header line by `makefile_recipes`.
    """
    seen: set[str] = set()
    pending = list(roots)
    while pending:
        target = pending.pop()
        if target in seen:
            continue
        seen.add(target)
        body = recipes.get(target)
        if body is None:
            continue
        pending.extend(make_targets("\n".join(body.commands)) & recipes.keys())
        pending.extend(body.prerequisites & recipes.keys())
    return seen


def runs_cargo(recipe: Recipe) -> bool:
    """Whether a recipe line launches cargo (build, clippy, test, run, ...)."""
    return any(
        launched_words(command)[:1] == ["cargo"]
        for command in recipe.commands
        if not _is_comment(command)
    )


#: Make targets holding tests that only the local gate runs: they load real
#: model weights, and CI never downloads models (maintainer ruling,
#: 2026-12-09). No CI job reaches them, so nothing but this check notices if
#: the gate stops running them. Rust test targets are checked the same way by
#: `xtask test-targets check` (its GateOnly rows), and pytest markers by
#: `unreached_gate_only_markers`.
GATE_ONLY: dict[str, str] = {
    "batchalign-dashboard-e2e-real-models": (
        "the dashboard's real-model e2e journey runs morphotag to completion, "
        "which needs Stanza's weights"
    ),
}

#: How pytest.ini declares a marker whose tests only the local gate runs:
#: `name: gate-only: <why>`.
GATE_ONLY_MARKER = re.compile(r"\s+([A-Za-z_][A-Za-z0-9_]*):\s*gate-only:")


def unreached_gate_only_markers(
    ini_text: str, recipes: dict[str, Recipe], hook_targets: set[str]
) -> list[str]:
    """Each gate-only pytest marker that no recipe the gate reaches selects.

    The default selection in pytest.ini leaves such a marker out, so if the
    gate stops running `pytest -m <marker>`, its tests run nowhere.
    """
    markers = [
        match.group(1)
        for line in ini_text.splitlines()
        if (match := GATE_ONLY_MARKER.match(line))
    ]
    selected = {
        words[index + 1]
        for target in hook_targets
        if target in recipes
        for command in recipes[target].commands
        if not _is_comment(command)
        for words in [launched_words(command)]
        if words[:1] == ["pytest"]
        for index in range(len(words) - 1)
        if words[index] == "-m"
    }
    return [marker for marker in markers if marker not in selected]


def misordered_compile_inputs(gate_text: str, recipes: dict[str, Recipe]) -> list[str]:
    """Each `COMPILE_INPUTS` producer the gate runs late or not at all.

    A producer must be one of the gate's own top-level make steps, before the
    first step whose reachable targets launch cargo.
    """
    steps = [target for target in make_target_sequence(gate_text) if target in recipes]
    compiling = [
        index
        for index, step in enumerate(steps)
        if any(
            runs_cargo(recipes[t]) for t in reachable({step}, recipes) if t in recipes
        )
    ]
    if not compiling:
        return []
    first_compile = compiling[0]
    errors = []
    for producer, reader in COMPILE_INPUTS.items():
        position = steps.index(producer) if producer in steps else None
        if position is None or position > first_compile:
            errors.append(
                f"'make {producer}' must run before 'make {steps[first_compile]}': {reader}"
            )
    return errors


def invalid_exemption_invariants(
    recipes: dict[str, Recipe], gate_targets: set[str]
) -> list[str]:
    """Return exemptions whose executable recipe no longer earns its reason.

    Whole-line comments are deliberately excluded and a real recipe line must
    start with the promised command. Otherwise a comment or `echo` can keep
    this gate green after the actual build regresses to a debug PEP 517 profile.
    A producer wrapper also needs its real default-profile/backend contract
    tests reached by the gate, not merely a plausible command in the recipe.
    """
    invalid: list[str] = []
    for target, exemption in EXEMPT.items():
        if not isinstance(exemption, RecipeInvariantExemption):
            continue
        required = exemption.required_recipe_prefix
        recipe = recipes.get(target, Recipe(frozenset(), ()))
        executable_lines = [
            line.strip() for line in recipe.commands if not _is_comment(line)
        ]
        if not any(line.startswith(required) for line in executable_lines):
            invalid.append(
                f"make {target}: exemption requires executable recipe prefix "
                f"{required!r}"
            )
        if exemption.required_gate_target not in gate_targets:
            invalid.append(
                f"make {target}: exemption requires gate coverage of "
                f"{exemption.required_gate_target!r}"
            )
    return invalid


def is_push_triggered(text: str) -> bool:
    """Does this workflow run on a push to main, or on a PR against it?

    Those are the runs a developer can turn red by pushing, so they are exactly
    the ones the hook is supposed to predict. Read as text rather than parsed:
    the alternative is a YAML dependency in a script whose whole job is to be
    runnable from a git hook on any checkout, and the two trigger keys are
    unambiguous at the top level of every workflow here.
    """
    header = text.split("\njobs:", 1)[0]
    return "\n  push:" in header or "\n  pull_request:" in header


def main() -> int:
    if not GATE.is_file():
        print(f"missing {GATE}", file=sys.stderr)
        return 2

    recipes = makefile_recipes()
    hook_roots = make_targets(GATE.read_text(encoding="utf-8")) & recipes.keys()
    if not hook_roots:
        print(
            "the local gate invokes no make target at all; either it was "
            "rewritten to call cargo directly (in which case this check needs "
            "updating) or it is not gating anything",
            file=sys.stderr,
        )
        return 1
    hook_targets = reachable(hook_roots, recipes)

    misordered = misordered_compile_inputs(GATE.read_text(encoding="utf-8"), recipes)
    if misordered:
        print(
            "the local gate compiles before building what it compiles:", file=sys.stderr
        )
        for error in misordered:
            print(f"  {error}", file=sys.stderr)
        return 1

    invalid_invariants = invalid_exemption_invariants(recipes, hook_targets)
    if invalid_invariants:
        print("CI exemption invariants are false:", file=sys.stderr)
        for invalid in invalid_invariants:
            print(f"  {invalid}", file=sys.stderr)
        return 1

    missing: list[Uncovered] = []
    raw: list[tuple[str, str]] = []
    exempt_seen: set[str] = set()
    for workflow in sorted(WORKFLOWS.glob("*.yml")):
        text = workflow.read_text(encoding="utf-8")
        # EVERY push-triggered workflow, not just the Rust one. Scoping this to
        # `batchalign-ci-rust` is what let a `ruff format --check` failure reach
        # main on 2026-08-14: the Python workflow was outside the scan, so its
        # gates were never compared against the hook at all. A workflow that
        # does not run on a push (release, the scheduled dependency audit) is
        # correctly out of scope, and that is now decided by its own triggers
        # rather than by which target it happens to name.
        if not is_push_triggered(text):
            continue
        for command in raw_verifiers(text):
            if command in RAW_VERIFIERS:
                exempt_seen.add(command)
            else:
                raw.append((workflow.name, command))
        # Intersected with the Makefile's own targets, so English prose in a
        # workflow comment ("make target", "make each ...") is not read as an
        # invocation. A workflow naming a target that does not exist fails in
        # CI on the first run and is not the silent drift this file is for.
        for target in sorted(make_targets(text) & recipes.keys()):
            if target in hook_targets or target in EXEMPT:
                continue
            missing.append(Uncovered(workflow=workflow.name, target=target))

    # An exemption no workflow uses any more is a hole waiting for a command
    # to match it again; it goes when its command does.
    stale = sorted(RAW_VERIFIERS.keys() - exempt_seen)
    if stale:
        print("RAW_VERIFIERS names commands no workflow runs:", file=sys.stderr)
        for command in stale:
            print(f"  {command}", file=sys.stderr)
        return 1

    if raw:
        print("CI runs a verifier the gate cannot see:", file=sys.stderr)
        for workflow_name, command in raw:
            print(f"  {workflow_name}: {command}", file=sys.stderr)
        print(
            "\nMake it a make target the workflow calls (and the gate, unless "
            "EXEMPT says why not), or add its exact text to RAW_VERIFIERS WITH "
            "a reason.",
            file=sys.stderr,
        )
        return 1

    if missing:
        print("local gate does not run what CI runs:", file=sys.stderr)
        for gap in missing:
            print(
                f"  {gap.workflow} runs 'make {gap.target}', the gate does not",
                file=sys.stderr,
            )
        print(
            "\nAdd it to scripts/gate.sh, or add it to EXEMPT in this file "
            "WITH a reason.",
            file=sys.stderr,
        )
        return 1

    # The platform dimension, which target names alone cannot show: CI lints
    # on x86_64 Linux and the gate runs on a developer machine. Type sizes
    # differ by target, so a host-only lint passed two pushes on 2026-12-02
    # that CI rejected (clippy::large_futures, 16,416 bytes on Linux). Any
    # gate that reaches `lint` must also reach the Linux cross-lint.
    if "lint" in hook_targets and CROSS_LINT not in hook_targets:
        print(
            f"local gate lints only the host platform: CI lints on x86_64 "
            f"Linux, so scripts/gate.sh must run 'make {CROSS_LINT}' too",
            file=sys.stderr,
        )
        return 1

    # Tests that only the gate runs: if it stops reaching them, they run
    # nowhere and every check stays green.
    unreached = [
        f"make {target}: {reason}"
        for target, reason in GATE_ONLY.items()
        if target not in hook_targets
    ] + [
        f"pytest -m {marker} (declared gate-only in pytest.ini)"
        for marker in unreached_gate_only_markers(
            PYTEST_INI.read_text(encoding="utf-8"), recipes, hook_targets
        )
    ]
    if unreached:
        print(
            "tests only the local gate runs, which scripts/gate.sh no longer reaches:",
            file=sys.stderr,
        )
        for line in unreached:
            print(f"  {line}", file=sys.stderr)
        return 1

    covered = ", ".join(sorted(hook_targets))
    print(f"local gate runs CI's targets ({covered})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
