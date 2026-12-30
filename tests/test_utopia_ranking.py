"""Constrained Utopia-Distance ranking: oracle excluded, floor enforced, regimes shift ranks."""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from benchmark.routing.figures import context as ctxmod
from benchmark.routing.figures import utopia_ranking as ur

_SUMMARY_CSV = (
    Path(__file__).resolve().parents[1]
    / "benchmark"
    / "routing"
    / "reports"
    / "strategy_summary.csv"
)


def _sample_rows() -> list[dict[str, str]]:
    return [
        {
            "strategy": "Oracle",
            "n_tasks": "181",
            "counted_n": "168",
            "AvgPerf%": "97.24",
            "TotalCost_cacheaware": "14.75",
            "CallsPerTask": "37.9",
            "OutTokPerTask": "12221",
            "sessions_p95": "1.0",
            "cost_p95": "0.41",
            "cost_cv": "3.36",
        },
        {
            "strategy": "Price-Cascade",
            "n_tasks": "181",
            "counted_n": "166",
            "AvgPerf%": "97.24",
            "TotalCost_cacheaware": "22.27",
            "CallsPerTask": "55.86",
            "OutTokPerTask": "18716",
            "sessions_p95": "4.0",
            "cost_p95": "0.73",
            "cost_cv": "2.79",
        },
        {
            "strategy": "Session-Cascade",
            "n_tasks": "181",
            "counted_n": "166",
            "AvgPerf%": "97.24",
            "TotalCost_cacheaware": "23.40",
            "CallsPerTask": "74.60",
            "OutTokPerTask": "25255",
            "sessions_p95": "7.0",
            "cost_p95": "1.12",
            "cost_cv": "2.73",
        },
        {
            "strategy": "Always-Frontier",
            "n_tasks": "181",
            "counted_n": "94",
            "AvgPerf%": "95.03",
            "TotalCost_cacheaware": "94.37",
            "CallsPerTask": "33.84",
            "OutTokPerTask": "15449",
            "sessions_p95": "1.0",
            "cost_p95": "0.99",
            "cost_cv": "0.56",
        },
        {
            "strategy": "Always-Cheap",
            "n_tasks": "181",
            "counted_n": "171",
            "AvgPerf%": "75.14",
            "TotalCost_cacheaware": "1.48",
            "CallsPerTask": "38.92",
            "OutTokPerTask": "12802",
            "sessions_p95": "1.0",
            "cost_p95": "0.02",
            "cost_cv": "0.92",
        },
    ]


class TestUtopiaRanking:
    def test_oracle_bound_is_excluded_from_ranking(self) -> None:
        scores = ur.compute_scores(_sample_rows())
        names = [s.strategy for s in scores]
        assert "Oracle" not in names
        assert len(scores) == 4

    def test_quality_floor_penalizes_cheap_low_accuracy_under_quality_first(self) -> None:
        scores = {s.strategy: s for s in ur.compute_scores(_sample_rows())}
        assert scores["Price-Cascade"].regime_ranks["quality_first"] == 1
        assert scores["Always-Cheap"].clears_floor is False
        assert scores["Always-Cheap"].regime_ranks["quality_first"] == 4
        # Under Budget-Tight weights, Always-Cheap jumps to #1.
        assert scores["Always-Cheap"].regime_ranks["budget_tight"] == 1
        # Under Latency-First weights, Always-Frontier jumps to #1.
        assert scores["Always-Frontier"].regime_ranks["latency_first"] == 1

    def test_tied_strategies_break_deterministically_alphabetically(self) -> None:
        rows = _sample_rows()
        base = {**rows[2], "strategy": "kNN-difficulty-cascade"}
        clone = {**rows[2], "strategy": "Difficulty-Band-cascade"}
        scores = ur.compute_scores([*rows, base, clone])
        by_name = {s.strategy: s for s in scores}
        assert by_name["Difficulty-Band-cascade"].regime_totals["quality_first"] == pytest.approx(
            by_name["kNN-difficulty-cascade"].regime_totals["quality_first"]
        )
        assert (
            by_name["Difficulty-Band-cascade"].regime_ranks["quality_first"]
            < by_name["kNN-difficulty-cascade"].regime_ranks["quality_first"]
        )
        assert (
            by_name["Difficulty-Band-cascade"].naive_p_rank
            < by_name["kNN-difficulty-cascade"].naive_p_rank
        )

    def test_missing_or_nan_rows_are_filtered_and_zero_range_is_safe(self) -> None:
        rows = _sample_rows()
        # Equalize sessions_p95 across all rows to exercise zero-range normalization.
        for r in rows:
            r["sessions_p95"] = "1.0"
        bad_nan = {**rows[1], "strategy": "kNN-semantic", "AvgPerf%": "nan"}
        bad_empty = {**rows[1], "strategy": "kNN-semantic-tier", "cost_p95": ""}
        scores = ur.compute_scores([*rows, bad_nan, bad_empty])
        names = [s.strategy for s in scores]
        assert "kNN-semantic" not in names
        assert "kNN-semantic-tier" not in names
        assert len(scores) == 4
        assert all(s.s_t >= 0.0 for s in scores)

    def test_committed_summary_golden_values_and_naive_p_inversion(self) -> None:
        with _SUMMARY_CSV.open() as fh:
            rows = list(csv.DictReader(fh))
        scores = ur.compute_scores(rows)
        assert len(scores) == 11
        by_name = {s.strategy: s for s in scores}

        # Top overall and live ordering on committed 181-task corpus.
        assert scores[0].strategy == "Price-Cascade"
        assert scores[0].regime_totals["quality_first"] == pytest.approx(0.2791, abs=1e-4)
        assert by_name["Session-Cascade"].regime_ranks["quality_first"] == 4
        assert by_name["kNN-semantic-cascade"].regime_ranks["quality_first"] == 5

        # Naive-P rank inversion: kNN-semantic-cascade outranks cheaper Session-Cascade.
        assert by_name["kNN-semantic-cascade"].naive_p_rank == 3
        assert by_name["Session-Cascade"].naive_p_rank == 4

        # Tied difficulty cascades stay in canonical alphabetical order.
        assert by_name["Difficulty-Band-cascade"].regime_ranks["quality_first"] == 6
        assert by_name["kNN-difficulty-cascade"].regime_ranks["quality_first"] == 7
        assert by_name["Difficulty-Band-cascade"].naive_p_rank == 5
        assert by_name["kNN-difficulty-cascade"].naive_p_rank == 6

        # Measured-only Always-Frontier sensitivity (90.43% pass rate drops #3 -> #7).
        sens_rows = [
            ({**r, "AvgPerf%": "90.43"} if r["strategy"] == "Always-Frontier" else dict(r))
            for r in rows
        ]
        sens = {s.strategy: s for s in ur.compute_scores(sens_rows)}
        assert sens["Always-Frontier"].clears_floor is False
        assert sens["Always-Frontier"].regime_ranks["quality_first"] == 7
        assert sens["Price-Cascade"].regime_ranks["quality_first"] == 1

    def test_render_smoke_writes_png(self, tmp_path: Path) -> None:
        with _SUMMARY_CSV.open() as fh:
            rows = list(csv.DictReader(fh))
        ctx = cast(
            "ctxmod.RoutingContext",
            SimpleNamespace(rows=rows, out_dir=tmp_path, provenance=lambda _m: None),
        )
        out = ur.render(ctx)
        assert out is not None and out.is_file() and out.stat().st_size > 10_000
