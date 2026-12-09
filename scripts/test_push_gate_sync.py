"""Regression checks for evidence accepted by the local CI coverage guard."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import check_push_gate_sync as checker
from check_push_gate_sync import make_targets, makefile_recipes, reachable

# Test state fixture-world: a temporary directory holding a fixture gate
# script, Makefile and workflow, which the checker's module paths are patched
# to for the test; removed when the test ends.
# Test concurrency fixture-world: none; each test makes its own directory and
# patches the module only inside its own `with` block.


class CoverageEvidenceTests(unittest.TestCase):
    def test_delegated_release_needs_command_and_reached_contract_tests(self):
        command = (
            "uv run --frozen --only-dev python -m "
            "scripts.build_python_extension wheel-release"
        )
        exemption = checker.RecipeInvariantExemption(
            "delegated optimized build", command, "workflow-contract"
        )
        for recipe, gate_targets, valid in [
            (command, {"workflow-contract"}, True),
            (command, set(), False),
            (f"# {command}", {"workflow-contract"}, False),
            (f'echo "{command}"', {"workflow-contract"}, False),
            (
                command.replace("wheel-release", "wheel-dev"),
                {"workflow-contract"},
                False,
            ),
            ("uv build", {"workflow-contract"}, False),
        ]:
            with self.subTest(recipe=recipe, gate_targets=gate_targets):
                recipes = makefile_recipes(f"wheel:\n\t{recipe}\n")
                with patch.object(checker, "EXEMPT", {"wheel": exemption}):
                    errors = checker.invalid_exemption_invariants(recipes, gate_targets)
                self.assertEqual(not errors, valid)

    def test_checker_refuses_ci_target_mentioned_only_in_prose(self):
        """The whole checker, refusing a CI target the gate only mentions.

        Guards:      a gate whose `make missing` appears only in an echo or a
                     comment does not count as running it, so `main` exits 1
                     naming the target, and passes once the gate runs it
        Kind:        policy
        Not a type:  the gate script and Makefile are hand-written shell text
                     the checker reads; no Python type constrains them
        State:       [fixture-world]
        Concurrency: [fixture-world]
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gate = root / "gate.sh"
            makefile = root / "Makefile"
            workflows = root / "workflows"
            workflows.mkdir()
            gate.write_text("make root\n")
            makefile.write_text(
                'root:\n\t@echo "make missing"\n\t@# missing\nmissing:\n'
            )
            (workflows / "ci.yml").write_text(
                "on:\n  push:\njobs:\n  test:\n    run: make missing\n"
            )
            with patch.multiple(
                checker,
                GATE=gate,
                MAKEFILE=makefile,
                WORKFLOWS=workflows,
                GATE_ONLY={},
                PYTEST_INI=makefile,
                EXEMPT={},
                RAW_VERIFIERS={},
            ):
                with contextlib.redirect_stderr(io.StringIO()) as errors:
                    self.assertEqual(checker.main(), 1)
                self.assertIn("runs 'make missing'", errors.getvalue())
                gate.write_text("make root\nmake missing\n")
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(checker.main(), 0)

    def test_recipe_prose_cannot_claim_a_missing_gate(self):
        recipes = makefile_recipes(
            "root: prerequisite # missing\n"
            "\t@# missing is normally run by make missing\n"
            '\t@echo "make missing"\n'
            "\t@echo missing\n"
            "\t@$(MAKE) actual\n"
            "prerequisite:\n"
            "actual:\n"
            "missing:\n"
        )
        self.assertEqual(
            reachable({"root"}, recipes), {"root", "prerequisite", "actual"}
        )

    def test_gate_and_workflow_command_forms(self):
        self.assertEqual(
            make_targets(
                "  run: make lint-shell\n"
                'BATCHALIGN_BIN="$PWD/target/debug/batchalign3" make schema\n'
                "@$(MAKE) _python rust # make never\n"
                'echo "make imaginary"\n'
                "# make commented\n"
            ),
            {"lint-shell", "schema", "_python", "rust"},
        )

    def test_raw_verifier_step_is_refused(self):
        """The step that let a stale stub reach main on 2026-10-21.

        Guards:      a workflow step running a verifier directly (not through
                     a make target the gate also runs) makes `main` exit 1
                     naming it, and passes once the step runs the target
        Kind:        policy
        Not a type:  the workflow is YAML shell text written by hand; no
                     Python type constrains which commands it runs
        State:       [fixture-world]
        Concurrency: [fixture-world]
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gate = root / "gate.sh"
            makefile = root / "Makefile"
            workflows = root / "workflows"
            workflows.mkdir()
            gate.write_text("make typecheck\n")
            makefile.write_text("typecheck:\n\tuv run --no-sync mypy\n")
            workflow = workflows / "python.yml"
            workflow.write_text(
                "on:\n  push:\njobs:\n  types:\n    steps:\n"
                "      - name: Strict mypy\n"
                "        run: uv run --no-sync mypy\n"
            )
            with patch.multiple(
                checker,
                GATE=gate,
                MAKEFILE=makefile,
                WORKFLOWS=workflows,
                GATE_ONLY={},
                PYTEST_INI=makefile,
                EXEMPT={},
                RAW_VERIFIERS={},
            ):
                with contextlib.redirect_stderr(io.StringIO()) as errors:
                    self.assertEqual(checker.main(), 1)
                self.assertIn("python.yml: uv run --no-sync mypy", errors.getvalue())
                workflow.write_text(
                    workflow.read_text().replace(
                        "uv run --no-sync mypy", "make typecheck"
                    )
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(checker.main(), 0)

    def test_stale_raw_verifier_exemption_is_refused(self):
        """The whole checker, refusing an exemption nothing uses.

        Guards:      a RAW_VERIFIERS entry whose command no workflow runs any
                     longer makes `main` exit 1 naming it, so the exemption
                     list cannot keep reasons for steps that are gone
        Kind:        policy
        Not a type:  the exemption keys are exact command text matched
                     against hand-written workflows; no type links the two
        State:       [fixture-world]
        Concurrency: [fixture-world]
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gate = root / "gate.sh"
            makefile = root / "Makefile"
            workflows = root / "workflows"
            workflows.mkdir()
            gate.write_text("make root\n")
            makefile.write_text("root:\n")
            (workflows / "ci.yml").write_text(
                "on:\n  push:\njobs:\n  test:\n    run: make root\n"
            )
            gone = {"pytest gone": checker.HookExemption("was here once")}
            with patch.multiple(
                checker,
                GATE=gate,
                MAKEFILE=makefile,
                WORKFLOWS=workflows,
                GATE_ONLY={},
                PYTEST_INI=makefile,
                EXEMPT={},
                RAW_VERIFIERS=gone,
            ):
                with contextlib.redirect_stderr(io.StringIO()) as errors:
                    self.assertEqual(checker.main(), 1)
                self.assertIn("pytest gone", errors.getvalue())

    def test_verifiers_are_found_by_the_program_invoked(self):
        """Which workflow command lines count as checks.

        Guards:      the classifier judges a line by the program it launches,
                     past `uv run`, `python -m`, `sudo`, env assignments and
                     the no-model-downloads wrapper, so a wrapped `cargo test`
                     is still a check the gate must match and a wrapped build
                     or a URL naming a tool is not
        Kind:        policy
        Not a type:  the input is shell text inside workflow YAML, written by
                     hand; no Python type constrains it, so the reading is
                     shown on each command shape the workflows use
        State:       none
        Concurrency: none
        """
        for command, verifies in [
            ("uv run --no-sync mypy", True),
            ("uv run --no-sync python -m pytest batchalign", True),
            ("python3 -m unittest scripts/test_x.py", True),
            ("cargo test -p crate", True),
            ("cargo build -p crate", False),
            # The no-model-downloads wrapper launches its arguments: what it
            # runs decides, so a wrapped build is not a check and a wrapped
            # test is one.
            ("scripts/no-model-downloads.sh cargo build -p crate", False),
            ("scripts/no-model-downloads.sh uv run --no-sync pytest x", True),
            ("mdbook test", True),
            ("mdbook build", False),
            ("uv run --no-sync batchalign3 ipc-schema --check --output x/", True),
            ("uv run --no-sync python scripts/check_runtime_drift.py", True),
            ('curl -fsSL "https://x/shellcheck.tar.xz" -o shellcheck.tar.xz', False),
            ('sudo install "shellcheck-1/shellcheck" /usr/local/bin/shellcheck', False),
            ("SERVER=1 ./target/debug/batchalign3 serve start", False),
            ("batchalign3 version", True),
            ("bash scripts/run_react_dashboard_smoke.sh", True),
            ("./scripts/server_startup_smoke.sh", True),
            ("uv run --no-sync python -m scripts.verify_hub_selection_loads", True),
            ("bash -c 'echo scripts/x'", False),
            ("cp installers/install-batchalign3.sh dist/", False),
        ]:
            with self.subTest(command=command):
                self.assertEqual(checker.is_verifier(command), verifies)

    def test_gate_only_marker_must_be_selected_by_a_reached_recipe(self):
        """The check that a gate-only pytest marker still runs somewhere.

        Guards:      a marker pytest.ini declares `gate-only:` (its tests load
                     real model weights, which CI never downloads) counts as
                     run only when a recipe the gate reaches launches
                     `pytest -m <marker>`; a commented-out line, a recipe the
                     gate does not reach, or a marker undeclared as gate-only
                     does not change that
        Kind:        policy
        Not a type:  the declaration is pytest.ini text and the selection is
                     Makefile text, both written by hand; no Python type spans
                     the two files, so the reading is shown on each shape
        State:       none
        Concurrency: none
        """
        ini = (
            "[pytest]\nmarkers =\n"
            "    live_models: gate-only: loads weights\n"
            "    golden: real models, not gate-only\n"
        )
        recipes = makefile_recipes(
            "reached:\n\t# uv run --no-sync python -m pytest batchalign -m live_models\n"
            "elsewhere:\n\tuv run --no-sync python -m pytest batchalign -m live_models\n"
            "selects:\n\tuv run --no-sync python -m pytest batchalign -m live_models\n"
        )
        self.assertEqual(
            checker.unreached_gate_only_markers(ini, recipes, {"reached"}),
            ["live_models"],
        )
        self.assertEqual(
            checker.unreached_gate_only_markers(ini, recipes, {"reached", "selects"}),
            [],
        )

    def test_run_blocks_skip_heredoc_bodies_and_comments(self):
        text = (
            "    steps:\n"
            "      - run: uv run --no-sync mypy\n"
            "      - run: |\n"
            "          # pytest in a comment\n"
            "          python3 - <<'PY'\n"
            "          import pytest\n"
            "          PY\n"
            "          cargo test -p x\n"
            "      - name: next\n"
        )
        self.assertEqual(
            checker.run_commands(text),
            ["uv run --no-sync mypy", "python3 - <<'PY'", "cargo test -p x"],
        )

    def test_gate_must_build_compile_inputs_before_it_compiles(self):
        """The order rule for files the Rust compile reads.

        Guards:      a gate that compiles before building `frontend/dist`, which
                     passed every name check and failed only in a clean worktree
                     (2026-12-04), because the dashboard build was exempt and
                     long-lived checkouts kept a stale `dist`
        Kind:        policy
        Not a type:  the order is the line order of a shell script that the
                     Python checker reads as text; no Python type can hold it
        State:       none
        Concurrency: none
        """
        makefile = (
            "produce:\n\tpython3 build_assets.py\n"
            "compile:\n\t$(MAKE) inner\n"
            "inner:\n\tcargo clippy -p x\n"
            "lint-shell:\n\tshellcheck x.sh\n"
        )
        recipes = makefile_recipes(makefile)
        cases = [
            ("make lint-shell\nmake produce\nmake compile\n", True),
            ("make produce\nmake lint-shell\nmake compile\n", True),
            ("make lint-shell\nmake compile\nmake produce\n", False),
            ("make lint-shell\nmake compile\n", False),
            ("make lint-shell\n", True),
        ]
        with patch.object(checker, "COMPILE_INPUTS", {"produce": "a test asset"}):
            for gate, valid in cases:
                with self.subTest(gate=gate):
                    errors = checker.misordered_compile_inputs(gate, recipes)
                    self.assertEqual(not errors, valid, errors)

    def test_prerequisite_cycle_terminates(self):
        recipes = makefile_recipes("first: second\nsecond: first\n")
        self.assertEqual(reachable({"first"}, recipes), {"first", "second"})


if __name__ == "__main__":
    unittest.main()
