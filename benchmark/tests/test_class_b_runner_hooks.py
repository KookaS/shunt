"""Unit and end-to-end tests for isolated prompt-augmentation flags
(--context-injector, --results-out) and trajectory-capture isolation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from benchmark import config
from benchmark.routing import integrity
from benchmark.runner import image_version, infer, run_matrix, swebench_harness, swebench_specs


def test_context_injector_validation_and_prepend(tmp_path: Path) -> None:
    """--context-injector fails closed on malformed/non-dict JSON upfront and prepends brief."""
    instance = {"instance_id": "django__django-11099", "problem_statement": "Original prompt."}

    assert infer.apply_context_injector(instance, None) == "Original prompt."
    assert infer.apply_context_injector(instance, "none") == "Original prompt."
    assert infer.context_injector_digest(None) is None

    handoff = tmp_path / "handoffs.json"
    handoff.write_text(
        json.dumps({"django__django-11099": "Likely files: django/contrib/auth/validators.py"})
    )
    spec = f"json:{handoff}"
    augmented = infer.apply_context_injector(instance, spec)
    assert augmented.startswith(
        "<localized_context>\nLikely files: django/contrib/auth/validators.py"
    )
    assert augmented.endswith("\n</localized_context>\n\nOriginal prompt.")
    digest = infer.context_injector_digest(spec)
    assert digest is not None and len(digest) == 12

    # Absent instance falls back cleanly to original statement
    other = {"instance_id": "sympy__sympy-1", "problem_statement": "Other prompt."}
    assert infer.apply_context_injector(other, spec) == "Other prompt."

    # Fail-closed checks upfront inside validate_context_injector
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json")
    list_json = tmp_path / "list.json"
    list_json.write_text("[1, 2, 3]")

    with pytest.raises(ValueError, match="unknown context_injector"):
        infer.validate_context_injector("bogus_injector")
    with pytest.raises(ValueError, match="not found"):
        infer.validate_context_injector(f"json:{tmp_path / 'missing.json'}")
    with pytest.raises(ValueError, match="malformed"):
        infer.validate_context_injector(f"json:{bad_json}")
    with pytest.raises(ValueError, match="must be an object"):
        infer.validate_context_injector(f"json:{list_json}")


def test_run_live_cell_prompt_hash_and_trajectory_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Active context_injector folds digest into prompt_hash and skips committed live capture."""
    handoff = tmp_path / "handoffs.json"
    handoff.write_text(json.dumps({"t1": "brief text"}))
    spec_str = f"json:{handoff}"

    fake_spec = SimpleNamespace(
        instance_id="t1",
        problem_statement="orig",
        image_ref="img:latest",
    )
    fake_mod = SimpleNamespace(
        DATASET_NAME="swe",
        DATASET_SPLIT="test",
        load_spec=lambda _cid: fake_spec,
    )
    fake_patch = infer.AgentPatch(
        patch="diff", in_tok=10, out_tok=5, calls=1, cost=0.01, exit_status="Submitted"
    )
    fake_harness = SimpleNamespace(
        report_path=tmp_path / "r.json", returncode=0, resolved={"t1": 1}
    )

    monkeypatch.setattr(swebench_specs, "spec_module_for", lambda _src: fake_mod)
    monkeypatch.setattr(swebench_specs, "manifest_source", lambda: "verified")
    monkeypatch.setattr(infer, "write_predictions", lambda _lines, p: p)
    monkeypatch.setattr(swebench_harness, "run_harness", lambda **_kw: fake_harness)
    monkeypatch.setattr(image_version, "used_image_digest", lambda _ref: "sha256:abc")
    monkeypatch.setattr(integrity, "scaffold_version", lambda: "v2")
    monkeypatch.setattr(integrity, "sampling_hash", lambda _m, _a: "sh")
    monkeypatch.setattr(integrity, "scaffold_prompt_hash", lambda: "baseph")

    captured_kwargs: dict[str, object] = {}

    def _fake_gen(_spec: object, _model: str, **kw: object) -> infer.AgentPatch:
        captured_kwargs.update(kw)
        return fake_patch

    monkeypatch.setattr(infer, "generate_patch_live", _fake_gen)
    capture_spy = mock.MagicMock()
    monkeypatch.setattr(infer, "_capture_escalation_trajectory", capture_spy)

    # Isolated Class B cell: prompt_hash carries injector digest AND live capture is skipped
    row_aug = infer.run_live_cell(
        "t1",
        "m1",
        tmp_path,
        "r1",
        cost_limit=1.0,
        context_injector=spec_str,
        isolate_artifacts=True,
    )
    assert captured_kwargs["context_injector"] == spec_str
    assert str(row_aug["prompt_hash"]).startswith("baseph:ctx:")
    assert capture_spy.call_count == 0

    # Isolated unaugmented control (b0, isolate_artifacts=True): base prompt_hash, capture skipped
    row_ctl = infer.run_live_cell(
        "t1", "m1", tmp_path, "r2", cost_limit=1.0, context_injector=None, isolate_artifacts=True
    )
    assert row_ctl["prompt_hash"] == "baseph"
    assert capture_spy.call_count == 0


def test_pilot_isolation_flags_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse non-full strategy, injector without --results-out, or --results-out == results.csv."""
    committed = tmp_path / "results.csv"
    committed.write_text("sentinel\n")
    handoff = tmp_path / "h.json"
    handoff.write_text(json.dumps({"t1": "brief"}))
    monkeypatch.setattr(config, "results_csv_path", lambda: committed)

    # Non-full strategy rejected by _dispatch before calling run_collect
    args_non_full = argparse.Namespace(
        strategy="cost_optimal",
        require_zero_cost=False,
        context_injector="none",
        results_out=str(tmp_path / "out.csv"),
    )
    assert run_matrix._dispatch(args_non_full) == 2

    # Active injector without --results-out rejected
    args_no_out = argparse.Namespace(
        strategy="full", context_injector=f"json:{handoff}", results_out=None
    )
    with pytest.raises(ValueError, match="requires --results-out"):
        run_matrix._validate_pilot_isolation_flags(args_no_out)

    # Active injector pointing at committed results.csv rejected
    args_same_out = argparse.Namespace(
        strategy="full", context_injector=f"json:{handoff}", results_out=str(committed)
    )
    with pytest.raises(ValueError, match="distinct from committed"):
        run_matrix._validate_pilot_isolation_flags(args_same_out)


def test_run_full_results_out_redirects_writes_and_protects_committed_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end _run_full with --cells, --context-injector, and --results-out writes ONLY to
    the isolated CSV while leaving committed results.csv byte-identical."""
    committed = tmp_path / "committed_results.csv"
    sentinel_text = "challenge_id,model,pass\nsentinel,m0,True\n"
    committed.write_text(sentinel_text)
    isolated_out = tmp_path / "pilot_b1.csv"
    handoff = tmp_path / "handoff.json"
    handoff.write_text(json.dumps({"t1": "Localized file: foo.py"}))
    injector = f"json:{handoff}"

    monkeypatch.setattr(config, "results_csv_path", lambda: committed)
    monkeypatch.setattr(config, "challenges_path", lambda: tmp_path / "challenges.json")
    monkeypatch.setattr(config, "enabled_models", lambda: ["m1"])
    monkeypatch.setattr(config, "models_missing_cache", lambda _ms: [])
    monkeypatch.setattr(config, "load_matrix", lambda _p=None: {"tasks": {"t1": {}}, "results": {}})
    monkeypatch.setattr(config, "sample_tasks", lambda ts, seed=42: list(ts))
    monkeypatch.setattr(config, "load_results", lambda _p=None: {})
    monkeypatch.setattr(config, "live_step_limit", lambda: 10)
    monkeypatch.setattr(config, "lanes_config", lambda: {})
    monkeypatch.setattr(config, "concordance_subset_models", lambda: set())
    monkeypatch.setattr(config, "register_collection_models", lambda _extra: None)
    monkeypatch.setattr(config, "benchmark_params", lambda: {"seed": 42})
    monkeypatch.setattr(config, "load_pricing", lambda: {"m1": {"input_cost_per_1m": 1.0}})
    monkeypatch.setattr(integrity, "all_hashes", lambda _src: {"t1": "spec_h1"})
    monkeypatch.setattr(integrity, "model_versions", lambda: {"m1": "v1"})
    monkeypatch.setattr(integrity, "scaffold_prompt_hash", lambda: "baseph")
    monkeypatch.setattr(integrity, "sampling_hash_map", lambda _ms: {"m1": "sh"})
    monkeypatch.setattr(run_matrix, "_has_keys", lambda: True)
    monkeypatch.setattr(run_matrix, "preflight_refuses", lambda *_a, **_kw: False)
    monkeypatch.setattr(
        run_matrix, "_arm_context", lambda _t, _m: ({"m1": ("high",)}, {"m1": {"high": "ah"}})
    )
    monkeypatch.setattr(
        run_matrix,
        "classify_cells",
        lambda *_a, **_kw: run_matrix.CellStatus(),
    )
    monkeypatch.setattr(swebench_specs, "manifest_source", lambda: "verified")
    monkeypatch.setattr(
        swebench_specs,
        "spec_module_for",
        lambda _src: SimpleNamespace(spec_image_refs=lambda _ts: {}),
    )

    fake_outcome = {
        "challenge_id": "t1",
        "model": "m1",
        "reasoning_arm": "high",
        "pass": True,
        "in_tok": 100,
        "out_tok": 20,
        "calls": 1,
        "real_cost": 0.01,
        "timeout_flag": False,
        "stop_reason": "solved",
        "image_digest": "sha256:img",
        "prompt_hash": f"baseph:ctx:{infer.context_injector_digest(injector)}",
    }
    with mock.patch.object(infer, "run_live_cell", return_value=fake_outcome) as mocked:
        ap = argparse.ArgumentParser()
        run_matrix._add_args(ap, "benchmark/benchmark.yaml")
        args = ap.parse_args(
            [
                "--strategy",
                "full",
                "--live",
                "--cells",
                "t1:m1:high",
                "--context-injector",
                injector,
                "--results-out",
                str(isolated_out),
                "--max-cost",
                "1.50",
                "--no-summary",
                "--no-plots",
            ]
        )
        rc = run_matrix._run_full(args)

    assert rc == 0
    assert committed.read_text() == sentinel_text
    assert isolated_out.is_file()
    out_text = isolated_out.read_text()
    assert "t1" in out_text and "m1" in out_text
    assert mocked.call_args.kwargs["context_injector"] == injector
    assert mocked.call_args.kwargs["isolate_artifacts"] is True
    assert str(mocked.call_args.kwargs["run_id"]).endswith(
        f"-ctx-{infer.context_injector_digest(injector)}"
    )
