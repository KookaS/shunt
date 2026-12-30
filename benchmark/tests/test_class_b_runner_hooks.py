"""Unit tests for isolated Class B context-injector and --results-out pilot runner hooks."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from jinja2 import Environment

from benchmark import config
from benchmark.routing import integrity
from benchmark.runner import image_version, infer, run_matrix, swebench_harness, swebench_specs


def test_context_injector_validation_and_template_outside_pr_description(tmp_path: Path) -> None:
    """load_context_injector fails closed; hints inject outside <pr_description>."""
    assert infer.validate_context_injector(None) is None
    assert infer.validate_context_injector("none") is None
    assert infer.context_injector_digest("none") is None

    with pytest.raises(ValueError, match="unknown context_injector"):
        infer.validate_context_injector("bogus:foo")
    with pytest.raises(ValueError, match="not found"):
        infer.validate_context_injector(f"json:{tmp_path / 'missing.json'}")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json")
    with pytest.raises(ValueError, match="unreadable/malformed"):
        infer.validate_context_injector(f"json:{bad_json}")

    bad_val = tmp_path / "bad_val.json"
    bad_val.write_text(json.dumps({"t1": ["not", "a", "string"]}))
    with pytest.raises(ValueError, match="non-empty string"):
        infer.validate_context_injector(f"json:{bad_val}")

    blank_val = tmp_path / "blank_val.json"
    blank_val.write_text(json.dumps({"t1": "   "}))
    with pytest.raises(ValueError, match="non-empty string"):
        infer.validate_context_injector(f"json:{blank_val}")

    handoff = tmp_path / "handoffs.json"
    handoff.write_text(
        json.dumps(
            {
                "django__django-1": (
                    "Likely files: django/contrib/auth/validators.py\n"
                    "Pattern: {{foo}} {% endraw %} {%- endraw -%}"
                ),
            }
        )
    )
    spec = f"json:{handoff}"
    loaded = infer.load_context_injector(spec)
    assert loaded is not None and len(loaded.digest) == 12

    # Content-addressed digest is identical regardless of path formatting/whitespace.
    assert infer.context_injector_digest(f"json: {handoff} ") == loaded.digest

    # Fail-closed when an instance is missing from an active injector mapping.
    with pytest.raises(ValueError, match="has no brief for instance"):
        infer.resolve_context_brief("unknown__task-2", loaded)

    # Structural injection places <advisory_codebase_hints> strictly AFTER </pr_description>.
    base_tpl = (
        "<pr_description>\nConsider:\n{{task}}\n</pr_description>\n\n"
        "<instructions>\nFix it.\n</instructions>"
    )
    brief = infer.resolve_context_brief("django__django-1", loaded)
    assert brief is not None
    patched_tpl = infer.inject_advisory_hints_into_template(base_tpl, brief)
    pr_close_idx = patched_tpl.index("</pr_description>")
    hint_open_idx = patched_tpl.index("<advisory_codebase_hints")
    instr_open_idx = patched_tpl.index("<instructions>")
    assert pr_close_idx < hint_open_idx < instr_open_idx
    assert "{{task}}" in patched_tpl[:pr_close_idx]
    rendered = Environment().from_string(patched_tpl).render(task="Fix bug X")
    assert "<pr_description>\nConsider:\nFix bug X\n</pr_description>" in rendered
    assert "Pattern: {{foo}} {% endraw %} {%- endraw -%}" in rendered
    assert (
        rendered.index("</pr_description>")
        < rendered.index("<advisory_codebase_hints")
        < rendered.index("<instructions>")
    )

    with pytest.raises(ValueError, match="missing '</pr_description>'"):
        infer.inject_advisory_hints_into_template("No tags here {{task}}", brief)


def test_run_live_cell_prompt_hash_and_trajectory_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Isolated/injected cells stamp prompt_hash, skip escalation capture, and normalize 'none'."""
    handoff = tmp_path / "handoffs.json"
    handoff.write_text(json.dumps({"t1": "brief text"}))
    spec_str = f"json:{handoff}"

    fake_spec = mock.MagicMock(spec=swebench_specs.SwebenchSpec)
    fake_spec.instance_id = "t1"
    fake_spec.problem_statement = "orig"
    fake_spec.image_ref = "img:latest"
    fake_mod = SimpleNamespace(
        DATASET_NAME="swe",
        DATASET_SPLIT="test",
        load_spec=lambda cid: fake_spec if cid == "t1" else None,
    )
    monkeypatch.setattr(swebench_specs, "manifest_source", lambda: "swebench_verified")
    monkeypatch.setattr(swebench_specs, "spec_module_for", lambda _src: fake_mod)
    monkeypatch.setattr(
        infer,
        "generate_patch_live",
        lambda *_a, **_kw: infer.AgentPatch(
            patch="diff --git a/x b/x\n",
            in_tok=10,
            out_tok=5,
            calls=1,
            cost=0.001,
            exit_status="Submitted",
        ),
    )
    monkeypatch.setattr(
        swebench_harness,
        "run_harness",
        lambda **_kw: SimpleNamespace(
            report_path=tmp_path / "r.json",
            returncode=0,
            resolved={"t1": True},
        ),
    )
    monkeypatch.setattr(image_version, "used_image_digest", lambda _r: "sha256:abc")
    monkeypatch.setattr(integrity, "scaffold_prompt_hash", lambda: "baseph")
    monkeypatch.setattr(integrity, "scaffold_version", lambda: "v1")
    monkeypatch.setattr(integrity, "sampling_hash", lambda _m, _a: "sh")

    captured: list[str] = []
    monkeypatch.setattr(
        infer,
        "_capture_escalation_trajectory",
        lambda _p, cid, _m, _a, _r: captured.append(cid),
    )

    out_inj = infer.run_live_cell(
        "t1",
        "m1",
        work_dir=tmp_path,
        run_id="r1",
        arm="high",
        context_injector=spec_str,
        isolate_artifacts=True,
        isolation_tag="abc123def456",
    )
    assert out_inj["prompt_hash"] == f"baseph:ctx:{infer.context_injector_digest(spec_str)}"
    assert captured == []

    # Literal 'none' normalizes to None (captures escalation when non-isolated).
    out_none = infer.run_live_cell(
        "t1",
        "m1",
        work_dir=tmp_path,
        run_id="r2",
        arm="high",
        context_injector="none",
        isolate_artifacts=False,
    )
    assert out_none["prompt_hash"] == "baseph"
    assert captured == ["t1"]

    # Missing instance brief fails closed before launching the scaffold.
    with pytest.raises(ValueError, match="has no brief for instance"):
        infer.run_live_cell(
            "t_missing",
            "m1",
            work_dir=tmp_path,
            run_id="r3",
            arm="high",
            context_injector=spec_str,
            isolate_artifacts=True,
        )


def test_invoke_scaffold_isolates_trajectory_id_for_both_control_and_injected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Isolated b0 control (__iso-<tag>) and injected (__iso-<tag>__ctx-<digest>) never collide."""
    handoff = tmp_path / "handoffs.json"
    handoff.write_text(json.dumps({"t1": "hint"}))
    spec_str = f"json:{handoff}"
    expected_digest = infer.context_injector_digest(spec_str)

    fake_spec = mock.MagicMock(spec=swebench_specs.SwebenchSpec)
    fake_spec.instance_id = "t1"
    fake_spec.problem_statement = "orig"
    fake_spec.image_ref = "img:latest"
    seen_tids: list[str] = []

    def _fake_attempt(_inst, _ms, _mk, trajectory_id, *_args, **_kw):
        seen_tids.append(trajectory_id)
        return infer.AgentPatch(
            patch="", in_tok=1, out_tok=1, calls=1, cost=0.0, exit_status="Submitted"
        )

    monkeypatch.setattr(
        infer,
        "_instance_from_spec",
        lambda s: {"instance_id": s.instance_id, "problem_statement": s.problem_statement},
    )
    monkeypatch.setattr(infer, "litellm_model_target", lambda m: (m, {}))
    monkeypatch.setattr(infer, "_invoke_scaffold_attempt", _fake_attempt)
    monkeypatch.setattr(config, "resume_enabled", lambda: False)

    infer._invoke_scaffold(fake_spec, "m1", "high", context_injector=None, isolation_tag=None)
    infer._invoke_scaffold(
        fake_spec, "m1", "high", context_injector=None, isolation_tag="iso111222333"
    )
    infer._invoke_scaffold(
        fake_spec, "m1", "high", context_injector=spec_str, isolation_tag="iso111222333"
    )

    assert len(seen_tids) == 3
    assert seen_tids[1] == f"{seen_tids[0]}__iso-iso111222333"
    assert seen_tids[2] == f"{seen_tids[0]}__iso-iso111222333__ctx-{expected_digest}"


def test_validate_pilot_isolation_flags_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--context-injector needs isolated --results-out and --strategy full."""
    committed = tmp_path / "results.csv"
    committed.write_text("")
    injector = tmp_path / "h.json"
    injector.write_text(json.dumps({"t1": "hint"}))
    monkeypatch.setattr(config, "results_csv_path", lambda: committed)

    bad_no_out = SimpleNamespace(
        strategy="full", context_injector=f"json:{injector}", results_out=None
    )
    with pytest.raises(ValueError, match="requires --results-out"):
        run_matrix._validate_pilot_isolation_flags(bad_no_out)  # type: ignore[arg-type]

    bad_same_out = SimpleNamespace(
        strategy="full", context_injector=f"json:{injector}", results_out=str(committed)
    )
    with pytest.raises(ValueError, match="distinct from committed"):
        run_matrix._validate_pilot_isolation_flags(bad_same_out)  # type: ignore[arg-type]

    bad_strat = SimpleNamespace(
        strategy="cost_optimal",
        context_injector=f"json:{injector}",
        results_out=str(tmp_path / "pilot.csv"),
    )
    with pytest.raises(ValueError, match="--strategy full"):
        run_matrix._validate_pilot_isolation_flags(bad_strat)  # type: ignore[arg-type]

    ok_args = SimpleNamespace(
        strategy="full",
        context_injector=f"json:{injector}",
        results_out=str(tmp_path / "pilot.csv"),
    )
    out_path, inj, isolate = run_matrix._validate_pilot_isolation_flags(ok_args)  # type: ignore[arg-type]
    assert out_path == tmp_path / "pilot.csv"
    assert inj == f"json:{injector}"
    assert isolate is True


def test_history_path_isolates_pilot_csv_in_same_directory(tmp_path: Path) -> None:
    """Pilot CSV beside committed results.csv writes to its own history ledger."""
    committed = tmp_path / "results.csv"
    pilot = tmp_path / "pilot_b1.csv"
    assert run_matrix._history_path(committed) == tmp_path / "artifacts" / "results_history.csv"
    assert run_matrix._history_path(pilot) == tmp_path / "artifacts" / "pilot_b1_history.csv"


def test_run_full_isolated_non_cells_uses_real_classify_and_skips_summary_plots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non---cells isolated _run_full classifies against pilot CSV and skips summary/plots."""
    committed = tmp_path / "results.csv"
    pilot = tmp_path / "pilot_b1.csv"
    injector = tmp_path / "h.json"
    injector.write_text(json.dumps({"t1": "hint for t1"}))
    inj_digest = infer.context_injector_digest(f"json:{injector}")
    assert inj_digest is not None

    # Populate committed results.csv with a FRESH baseline row for t1:m1:high.
    committed_row = {k: "" for k in integrity.RESULTS_FIELDS}
    committed_row.update(
        {
            "challenge_id": "t1",
            "model": "m1",
            "lane": "m1",
            "reasoning": "high",
            "rep": "0",
            "pass": "True",
            "in_tok": "10",
            "out_tok": "5",
            "calls": "1",
            "real_cost": "0.001",
            "version_hash": "h1",
            "model_version": "m1",
            "arm_hash": "ah1",
            "step_limit": "150",
            "cost_limit": "1.0",
            "scaffold_version": "v1",
            "sampling_hash": "sh1",
            "prompt_hash": "baseph",
            "stop_reason": "solved",
        }
    )
    with committed.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(integrity.RESULTS_FIELDS))
        w.writeheader()
        w.writerow(committed_row)
    committed_before = committed.read_text()

    monkeypatch.setattr(config, "results_csv_path", lambda: committed)
    monkeypatch.setattr(config, "challenges_path", lambda: tmp_path / "challenges.json")
    monkeypatch.setattr(
        config,
        "load_matrix",
        lambda _p: {"t1": {"models": {"m1": {"pass": True}}}},
    )
    monkeypatch.setattr(swebench_specs, "manifest_source", lambda: "swebench_verified")
    monkeypatch.setattr(
        swebench_specs,
        "spec_module_for",
        lambda _s: SimpleNamespace(spec_image_refs=lambda _t: {}),
    )
    monkeypatch.setattr(config, "enabled_models", lambda: ["m1"])
    monkeypatch.setattr(config, "register_collection_models", lambda _e: None)
    monkeypatch.setattr(integrity, "all_hashes", lambda _src=None: {"t1": "h1"})
    monkeypatch.setattr(integrity, "model_versions", lambda: {"m1": "m1"})
    monkeypatch.setattr(integrity, "swebench_spec_hash", lambda _cid: "h1")
    monkeypatch.setattr(config, "resource_config", lambda _args=None: None)
    monkeypatch.setattr(config, "memory_config", lambda _args=None: None)
    monkeypatch.setattr(config, "sample_tasks", lambda ks, seed=42: list(ks))
    monkeypatch.setattr(config, "benchmark_params", lambda: {"seed": 42})
    monkeypatch.setattr(config, "live_step_limit", lambda: 150)
    monkeypatch.setattr(config, "concordance_subset_models", lambda: set())
    monkeypatch.setattr(config, "concordance_fanout_cap", lambda: 1)
    monkeypatch.setattr(config, "models_missing_cache", lambda _ms: [])
    monkeypatch.setattr(config, "lanes_config", lambda: {})
    monkeypatch.setattr(config, "default_arm_ids", lambda: {"m1": "high"})
    monkeypatch.setattr(config, "_pricing_dict", lambda: {"m1": {"input": 1.0, "output": 2.0}})
    monkeypatch.setattr(
        run_matrix,
        "_arm_context",
        lambda _t, _m: ({("t1", "m1"): ["high"]}, {"m1": {"high": "ah1"}}),
    )
    monkeypatch.setattr(integrity, "scaffold_prompt_hash", lambda: "baseph")
    monkeypatch.setattr(integrity, "scaffold_version", lambda: "v1")
    monkeypatch.setattr(integrity, "sampling_hash_map", lambda _ms: {"m1": {"high": "sh1"}})
    monkeypatch.setattr(run_matrix, "_has_keys", lambda: True)
    monkeypatch.setattr(run_matrix, "preflight_refuses", lambda *_a, **_kw: False)
    monkeypatch.setattr(run_matrix, "_report_coverage", lambda *_a, **_kw: None)

    summary_called: list[bool] = []
    plots_called: list[bool] = []
    monkeypatch.setattr(
        run_matrix, "refresh_summary", lambda *_a, **_kw: summary_called.append(True)
    )
    monkeypatch.setattr(
        run_matrix, "regenerate_plots", lambda *_a, **_kw: plots_called.append(True)
    )

    fake_outcome = {
        "task_id": "t1",
        "model": "m1",
        "pass": True,
        "in_tok": 10,
        "out_tok": 5,
        "calls": 1,
        "real_cost": 0.001,
        "timeout_flag": False,
        "stop_reason": "solved",
        "image_digest": "",
        "step_limit": "150",
        "cost_limit": "1.0",
        "scaffold_version": "v1",
        "sampling_hash": "sh1",
        "prompt_hash": f"baseph:ctx:{inj_digest}",
    }

    # First pass (no --cells, NO --no-summary/--no-plots): committed results.csv already has t1,
    # yet isolated pilot.csv does not, so REAL classify_cells MUST schedule t1 and write pilot.csv!
    cli_args = [
        "run_matrix.py",
        "--strategy",
        "full",
        "--live",
        "--max-cost",
        "1.0",
        "--context-injector",
        f"json:{injector}",
        "--results-out",
        str(pilot),
    ]
    monkeypatch.setattr(sys, "argv", cli_args)
    with mock.patch.object(infer, "run_live_cell", return_value=fake_outcome) as mocked:
        rc = run_matrix.main()
    assert rc == 0
    assert committed.read_text() == committed_before
    assert pilot.is_file()
    assert mocked.call_count == 1
    assert summary_called == []
    assert plots_called == []

    call_kw = mocked.call_args.kwargs
    expected_iso = run_matrix._isolation_tag(pilot, True)
    assert call_kw["isolate_artifacts"] is True
    assert call_kw["isolation_tag"] == expected_iso
    assert str(call_kw["run_id"]).endswith(f"-iso-{expected_iso}-ctx-{inj_digest}")

    # Second pass (resume): pilot.csv now holds t1 with matching :ctx:<digest> prompt_hash,
    # so REAL classify_cells MUST mark it FRESH and run 0 live cells!
    monkeypatch.setattr(sys, "argv", cli_args)
    with mock.patch.object(infer, "run_live_cell", return_value=fake_outcome) as mocked_resume:
        rc2 = run_matrix.main()
    assert rc2 == 0
    assert mocked_resume.call_count == 0
