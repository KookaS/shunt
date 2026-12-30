"""Constrained Utopia-Distance ranking: oracle excluded, floor enforced, regimes shift ranks."""

from __future__ import annotations

from benchmark.routing.figures import utopia_ranking as ur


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
