"""utopia_ranking.png — Constrained Utopia-Distance ranking across four priority regimes."""

# WHY UTOPIA DISTANCE INSTEAD OF PURE PARETO DISTANCE. pareto_dimensions.png proves that no
# single strategy sits on all six 2D Pareto frontiers. Measuring bare distance to those 2D
# frontiers does NOT fix that under quality-first preferences: a cheap low-quality policy
# (Always-Cheap, 22pp below the top pass rate) sits at distance 0 on Cost, Output Tokens and
# Cost p95, while kNN-semantic-cascade outranks cheaper Session-Cascade on live-frontier count
# alone. Constrained Utopia-Distance measures each strategy's weighted normalized shortfall
# from the ideal (Utopia) point z* across four grouped objective dimensions — quality (with
# a convex floor penalty below Q_max - 3pp), log-cost, latency proxies (calls + output tokens)
# and tail risk (p95 sessions + p95 cost) — and compares how the ranking moves across four
# operator weight regimes.

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from matplotlib.patches import Patch

from benchmark import plot_frame
from benchmark.plot_frame import Annotations, FigureSpec
from benchmark.routing.figures import context as ctxmod
from benchmark.routing.figures.pareto_dimensions import DIMENSIONS
from benchmark.routing.metrics import Axis, _dominates, pareto_front
from benchmark.routing.strategy_class import StrategyClass, classify, is_live

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from matplotlib.axes import Axes

_QUALITY: Final[str] = "AvgPerf%"
_FLOOR_BAND_PP: Final[float] = 3.0
_FLOOR_PENALTY_GAIN: Final[float] = 0.50
_FLOOR_PENALTY_EXP: Final[float] = 1.5

# Okabe-Ito CVD-safe palette for the four additive penalty groups in Panel A.
_COL_Q: Final[str] = "#D55E00"  # vermilion — quality shortfall + floor penalty
_COL_C: Final[str] = "#0072B2"  # blue — log-cost shortfall
_COL_L: Final[str] = "#E69F00"  # orange — latency proxies (calls + output tokens)
_COL_T: Final[str] = "#CC79A7"  # reddish-purple — tail risk (p95 sessions + p95 cost)

# Distinct class-aware strokes for Panel B (bump chart).
_LIVE_GREEN: Final[str] = "#009E73"
_BLOCKED_BLUE: Final[str] = "#0072B2"
_MUTED_GREY: Final[str] = "#8A8A8A"


@dataclass(frozen=True)
class Regime:
    """One operator weight vector across (quality, log-cost, latency proxies, tail risk)."""

    key: str
    name: str
    short: str
    w_q: float
    w_c: float
    w_l: float
    w_t: float

    @property
    def label(self) -> str:
        """Display label with integer percentage weights."""
        return (
            f"{self.name} (Q{round(self.w_q * 100)} C{round(self.w_c * 100)} "
            f"L{round(self.w_l * 100)} T{round(self.w_t * 100)})"
        )


REGIMES: Final[tuple[Regime, ...]] = (
    Regime("quality_first", "Quality-First", "Quality-\nFirst", 0.55, 0.25, 0.12, 0.08),
    Regime("balanced", "Balanced", "Balanced", 0.40, 0.35, 0.15, 0.10),
    Regime("budget_tight", "Budget-Tight", "Budget-\nTight", 0.25, 0.55, 0.10, 0.10),
    Regime("latency_first", "Latency-First", "Latency-\nFirst", 0.40, 0.15, 0.35, 0.10),
)

# Weights for the diagnostic signed Naive-P distance (across the 6 pareto_dimensions axes).
_NAIVE_P_WEIGHTS: Final[dict[str, float]] = {
    "TotalCost_cacheaware": 0.45,
    "CallsPerTask": 0.20,
    "OutTokPerTask": 0.15,
    "sessions_p95": 0.10,
    "cost_p95": 0.05,
    "cost_cv": 0.05,
}


@dataclass(frozen=True)
class StrategyScore:
    """Computed shortfalls, regime distances, ranks and Naive-P diagnostic for one strategy."""

    strategy: str
    cls: StrategyClass
    avg_perf: float
    cost_ca: float
    counted_n: int | None
    n_tasks: int
    clears_floor: bool
    s_q: float
    s_c: float
    s_l: float
    s_t: float
    naive_p_dist: float
    naive_p_rank: int
    regime_totals: dict[str, float]
    regime_parts: dict[str, tuple[float, float, float, float]]
    regime_ranks: dict[str, int]


SPEC = FigureSpec(
    title="No strategy wins every objective — Utopia distance ranks by priority regime",
    reading=(
        "TWO PANELS ON ONE RANKING PROBLEM. Panel A decomposes each non-oracle strategy's "
        "Constrained Utopia-Distance under Quality-First weights (55% quality with a convex "
        "floor penalty below Q_max - 3pp, 25% log10 cache-aware cost, 12% latency proxies "
        "averaging counted provider calls and output tokens per task, and 8% tail risk "
        "averaging p95 sessions and naive p95 per-task cost). Shorter bars are closer to the "
        "ideal point z* (best observed value on every axis across committed non-oracle "
        "strategies). Each bar's right label quotes its total distance and its signed "
        "Naive-P rank (weighted distance to the six live 2D Pareto polylines) to expose "
        "where bare Pareto distance inverts quality-first preference. Strategy class is "
        "tagged beside each name: [live] is configurable today, [blocked] needs engineering "
        "or policy gating, and [ctrl] is a control that must never ship. Panel B tracks how "
        "every strategy's rank (#1 at top) shifts across four operator priority regimes: "
        "Quality-First (55% Q, 25% C, 12% L, 8% T), Balanced (40% Q, 35% C, 15% L, 10% T), "
        "Budget-Tight (25% Q, 55% C, 10% L, 10% T) and Latency-First (40% Q, 15% C, 35% L, "
        "10% T). Solid curves are live strategies; dashed curves are blocked cascades; "
        "dotted grey curves are controls and dominated cascades."
    ),
    goal=(
        "Pick the column in Panel B that matches your deployment's priority regime, read the "
        "highest-ranked [live] curve for what you can ship today, and compare it against "
        "Panel A's stacked breakdown to see which objective drives its remaining gap to the "
        "top blocked candidate."
    ),
    definitions=(
        (
            "Constrained Utopia-Distance",
            "weighted sum of min-max normalized shortfalls from the ideal point z* over the "
            "committed non-oracle reference set across four grouped objective dimensions "
            "(quality with convex floor below Q_max - 3pp, log10 cost, latency proxies, "
            "tail risk). Lower is better; 0 would match the best non-oracle strategy on "
            "every axis simultaneously (axes remain empirically correlated across groups).",
        ),
        (
            "quality floor",
            "Q_max minus 3.0 percentage points. Strategies below this band incur an extra "
            "convex quality penalty (0.50 * excess^1.5 over the normalized shortfall below "
            "the floor) so a cheap low-accuracy policy cannot buy back rank #1 under "
            "quality-first weights.",
        ),
        (
            "Naive-P rank",
            "rank by weighted Euclidean distance to the six live 2D Pareto polylines "
            "(signed: 0 when on or undominated by the live frontier). Shown as a diagnostic "
            "contrast — it rewards being anywhere on a frontier, including at -22pp quality.",
        ),
    ),
    notes=(
        "Oracle (the hindsight bound) is excluded from both the Utopia reference bounds and "
        "the rankings, because no deployable router can observe realised task outcomes.",
        "Latency and tail groups use countable proxies (provider calls, output tokens, p95 "
        "sessions, naive p95 cost), not wall-clock stopwatch timings.",
        "An asterisk (*) on Always-Frontier marks partial counted-path coverage on panels B "
        "and D of pareto_dimensions.png; see Limits for its measured-only rank sensitivity.",
    ),
    limitations=(
        "PARTIAL-COVERAGE SENSITIVITY ON ALWAYS-FRONTIER. Always-Frontier's provider calls "
        "and output tokens are counted only over its non-imputed paths (a substantially "
        "smaller share than the cascade rows). When Always-Frontier is scored on its "
        "measured-only pass rate instead of the imputation-filled corpus pass rate, it "
        "drops below the quality floor and falls out of the top tier while Price-Cascade "
        "remains #1.",
        "TWO COST MODELS SHARE THE SCORE. The cost group uses the cache-aware corpus total "
        "(`TotalCost_cacheaware`), whereas the tail-cost half of the tail group uses the "
        "naive per-task p95 (`cost_p95`), because no per-task cache-aware series is "
        "published.",
        "The pass-rate axis is the same imputation-biased pass rate every figure in this set "
        "uses; every imputed cell is a pass, biasing quality upward by the share "
        "evidence_basis.png publishes.",
        "Rankings depend on the chosen weight regime, the convex floor parameters "
        "(gain=0.50, exponent=1.5 below Q_max - 3.0pp), and the min-max normalization "
        "bounds computed over the 11 committed non-oracle strategies. Panel B exposes "
        "weight-regime sensitivity across four operator regimes; adding or removing "
        "reference strategies can also shift the min-max bounds.",
    ),
)


def _num(row: Mapping[str, str], key: str) -> float | None:
    """One finite numeric cell, or None when absent or non-finite."""
    raw = row.get(key)
    if raw is None or str(raw).strip() == "":
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _norm(val: float, lo: float, hi: float, *, use_log: bool = False) -> float:
    """Normalize val into [0, 1] against [lo, hi], optionally in log10 space."""
    if use_log:
        lv = math.log10(max(val, 1e-9))
        llo = math.log10(max(lo, 1e-9))
        lhi = math.log10(max(hi, 1e-9))
        return max(0.0, (lv - llo) / max(lhi - llo, 1e-9))
    return max(0.0, (val - lo) / max(hi - lo, 1e-9))


def _dist_to_polyline(px: float, py: float, poly: list[tuple[float, float]]) -> float:
    """Shortest Euclidean distance from (px, py) to a piecewise-linear curve in [0, 1]^2."""
    if not poly:
        return 0.0
    if len(poly) == 1:
        return math.hypot(px - poly[0][0], py - poly[0][1])
    best = float("inf")
    for (x1, y1), (x2, y2) in zip(poly, poly[1:], strict=False):
        dx, dy = x2 - x1, y2 - y1
        seg2 = dx * dx + dy * dy
        if seg2 < 1e-12:
            d = math.hypot(px - x1, py - y1)
        else:
            t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / seg2))
            d = math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))
        if d < best:
            best = d
    return best


@dataclass(frozen=True)
class _ParsedRow:
    """Validated numeric fields for one rankable strategy row."""

    strategy: str
    cls: StrategyClass
    n_tasks: int
    counted_n: int | None
    metrics: dict[str, float]


@dataclass(frozen=True)
class _RawScore:
    """Intermediate shortfalls and per-regime penalties before rank assignment."""

    row: _ParsedRow
    s_q: float
    s_c: float
    s_l: float
    s_t: float
    totals: dict[str, float]
    parts: dict[str, tuple[float, float, float, float]]
    clears_floor: bool


def compute_scores(rows: list[dict[str, str]]) -> list[StrategyScore]:
    """Compute Constrained Utopia-Distance and signed Naive-P ranks over non-oracle rows."""
    required = (_QUALITY, *(d.column for d in DIMENSIONS))
    usable: list[_ParsedRow] = []
    for row in rows:
        name = str(row.get("strategy", ""))
        cls = classify(name).cls
        if cls is StrategyClass.BOUND:
            continue
        n_tasks = int(float(row.get("n_tasks", 0) or 0))
        if n_tasks <= 0:
            continue
        vals = {col: _num(row, col) for col in required}
        if any(v is None for v in vals.values()):
            continue
        counted_raw = _num(row, "counted_n")
        usable.append(
            _ParsedRow(
                strategy=name,
                cls=cls,
                n_tasks=n_tasks,
                counted_n=int(counted_raw) if counted_raw is not None else None,
                metrics={k: float(v) for k, v in vals.items() if v is not None},
            )
        )
    if len(usable) < 2:
        return []

    by_name = {r.strategy: r for r in usable}
    q_vals = [r.metrics[_QUALITY] for r in usable]
    q_min, q_max = min(q_vals), max(q_vals)
    q_floor = q_max - _FLOOR_BAND_PP

    bounds: dict[str, tuple[float, float]] = {}
    for dim in DIMENSIONS:
        col_vals = [r.metrics[dim.column] for r in usable]
        bounds[dim.column] = (min(col_vals), max(col_vals))

    # Signed Naive-P distance against live 2D Pareto polylines across all 6 dimensions.
    live_rows = {k: v for k, v in by_name.items() if is_live(k)}
    naive_dists: dict[str, float] = {k: 0.0 for k in by_name}
    for dim in DIMENSIONS:
        col = dim.column
        lo, hi = bounds[col]
        axes = (Axis(_QUALITY, "max"), Axis(col, "min"))
        pf = pareto_front(
            {k: {_QUALITY: v.metrics[_QUALITY], col: v.metrics[col]} for k, v in live_rows.items()},
            axes,
        )
        poly = sorted(
            (
                _norm(live_rows[k].metrics[col], lo, hi, use_log=dim.log),
                _norm(live_rows[k].metrics[_QUALITY], q_min, q_max),
            )
            for k, on_f in pf.members.items()
            if on_f
        )
        w = _NAIVE_P_WEIGHTS.get(col, 0.0)
        for name, rec in by_name.items():
            rec_pt = {_QUALITY: rec.metrics[_QUALITY], col: rec.metrics[col]}
            dom = any(
                _dominates(
                    {_QUALITY: live_rows[m].metrics[_QUALITY], col: live_rows[m].metrics[col]},
                    rec_pt,
                    axes,
                )
                for m in live_rows
                if m != name
            )
            if pf.members.get(name, False) or not dom:
                d = 0.0
            else:
                px = _norm(rec_pt[col], lo, hi, use_log=dim.log)
                py = _norm(rec_pt[_QUALITY], q_min, q_max)
                d = _dist_to_polyline(px, py, poly)
            naive_dists[name] += w * d

    # Compute shortfalls and regime totals.
    raw_scores: dict[str, _RawScore] = {}
    for name, rec in by_name.items():
        q = rec.metrics[_QUALITY]
        s_q_lin = max(0.0, (q_max - q) / max(q_max - q_min, 1e-9))
        below = max(0.0, (q_floor - q) / max(q_floor - q_min, 1e-9))
        s_q = s_q_lin + _FLOOR_PENALTY_GAIN * (below**_FLOOR_PENALTY_EXP)
        s_c = _norm(
            rec.metrics["TotalCost_cacheaware"],
            *bounds["TotalCost_cacheaware"],
            use_log=True,
        )
        s_l = 0.5 * _norm(rec.metrics["CallsPerTask"], *bounds["CallsPerTask"]) + 0.5 * _norm(
            rec.metrics["OutTokPerTask"], *bounds["OutTokPerTask"]
        )
        s_t = 0.5 * _norm(rec.metrics["sessions_p95"], *bounds["sessions_p95"]) + 0.5 * _norm(
            rec.metrics["cost_p95"], *bounds["cost_p95"]
        )
        totals: dict[str, float] = {}
        parts: dict[str, tuple[float, float, float, float]] = {}
        for reg in REGIMES:
            pq, pc, pl, pt = reg.w_q * s_q, reg.w_c * s_c, reg.w_l * s_l, reg.w_t * s_t
            totals[reg.key] = pq + pc + pl + pt
            parts[reg.key] = (pq, pc, pl, pt)
        raw_scores[name] = _RawScore(
            row=rec,
            s_q=s_q,
            s_c=s_c,
            s_l=s_l,
            s_t=s_t,
            totals=totals,
            parts=parts,
            clears_floor=q >= q_floor,
        )

    # Ranks per regime and for Naive-P (tie-broken deterministically by strategy name).
    regime_ranks: dict[str, dict[str, int]] = {}
    for reg in REGIMES:
        ordered = sorted(by_name, key=lambda n: (round(raw_scores[n].totals[reg.key], 8), n))
        regime_ranks[reg.key] = {n: i + 1 for i, n in enumerate(ordered)}

    naive_ordered = sorted(by_name, key=lambda n: (round(naive_dists[n], 8), n))
    naive_ranks = {n: i + 1 for i, n in enumerate(naive_ordered)}

    out: list[StrategyScore] = []
    for name in sorted(by_name, key=lambda n: regime_ranks["quality_first"][n]):
        entry = raw_scores[name]
        rec = entry.row
        out.append(
            StrategyScore(
                strategy=name,
                cls=rec.cls,
                avg_perf=rec.metrics[_QUALITY],
                cost_ca=rec.metrics["TotalCost_cacheaware"],
                counted_n=rec.counted_n,
                n_tasks=rec.n_tasks,
                clears_floor=entry.clears_floor,
                s_q=entry.s_q,
                s_c=entry.s_c,
                s_l=entry.s_l,
                s_t=entry.s_t,
                naive_p_dist=naive_dists[name],
                naive_p_rank=naive_ranks[name],
                regime_totals=dict(entry.totals),
                regime_parts=dict(entry.parts),
                regime_ranks={reg.key: regime_ranks[reg.key][name] for reg in REGIMES},
            )
        )
    return out


def _short_label(score: StrategyScore) -> str:
    """Compact label carrying class badge and partial-coverage asterisk when applicable."""
    tag = {
        StrategyClass.LIVE: "live",
        StrategyClass.BLOCKED: "blocked",
        StrategyClass.CONTROL: "ctrl",
        StrategyClass.BOUND: "bound",
    }[score.cls]
    star = "*" if score.counted_n is not None and score.counted_n < score.n_tasks * 0.7 else ""
    name = score.strategy.replace(" (within-task)", " (wt)")
    return f"{name}{star} [{tag}]"


def _draw_panel_a(ax: Axes, scores: list[StrategyScore]) -> None:
    """Panel A: Quality-First Constrained Utopia-Distance stacked decomposition."""
    n = len(scores)
    ys = list(range(n - 1, -1, -1))
    max_total = max((s.regime_totals["quality_first"] for s in scores), default=1.0)
    for y, sc in zip(ys, scores, strict=False):
        pq, pc, pl, pt = sc.regime_parts["quality_first"]
        tot = sc.regime_totals["quality_first"]
        left = 0.0
        for val, color in ((pq, _COL_Q), (pc, _COL_C), (pl, _COL_L), (pt, _COL_T)):
            if val > 0:
                ax.barh(y, val, left=left, height=0.64, color=color, edgecolor="none", zorder=3)
                left += val
        # Outline live strategies so configurable options pop immediately on the ranked list.
        if sc.cls is StrategyClass.LIVE:
            ax.barh(
                y,
                tot,
                left=0.0,
                height=0.64,
                facecolor="none",
                edgecolor="#1a1a1a",
                linewidth=1.1,
                zorder=4,
            )
        ax.text(
            tot + max_total * 0.015,
            y,
            f"{tot:.4f}  (Naive-P #{sc.naive_p_rank})",
            va="center",
            ha="left",
            fontsize=7.0,
            color=plot_frame.INK if sc.cls is StrategyClass.LIVE else plot_frame.MUTED,
            fontweight="bold" if sc.cls is StrategyClass.LIVE else "normal",
        )

    ax.set_yticks(ys)
    ax.set_yticklabels([_short_label(s) for s in scores], fontsize=7.6)
    for tick, sc in zip(ax.get_yticklabels(), scores, strict=False):
        if sc.cls is StrategyClass.LIVE:
            tick.set_fontweight("bold")
            tick.set_color("#1a1a1a")
        else:
            tick.set_color("#444444")
    ax.set_xlim(0.0, max_total * 1.38)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlabel("Constrained Utopia-Distance (lower = closer to ideal z*)", fontsize=8.3)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="x", color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Compact stacked-component legend in the open upper-right corner (short top bars).
    handles = [
        Patch(facecolor=color, label=label)
        for color, label in (
            (_COL_Q, "Quality + floor"),
            (_COL_C, "Log-Cost"),
            (_COL_L, "Latency proxies"),
            (_COL_T, "Tail risk"),
        )
    ]
    ax.legend(
        handles=handles,
        fontsize=7.2,
        loc="upper right",
        frameon=True,
        framealpha=0.95,
        ncol=1,
        handlelength=1.2,
        borderpad=0.5,
    )
    plot_frame.panel_label(ax, f"A · {REGIMES[0].label} vs Naive-P rank")


def _draw_panel_b(ax: Axes, scores: list[StrategyScore]) -> None:
    """Panel B: 4-Regime Rank Stability Bump Chart (#1 at top)."""
    xs = list(range(len(REGIMES)))
    n = len(scores)
    highlight_live = {
        "Session-Cascade": ("#009E73", "-", 2.3, "o"),
        "kNN-semantic-cascade": ("#0072B2", "-", 1.9, "s"),
        "Always-Frontier": ("#D55E00", "-", 2.1, "^"),
        "Always-Cheap": ("#E69F00", "-", 2.1, "D"),
    }
    for sc in scores:
        ranks = [sc.regime_ranks[reg.key] for reg in REGIMES]
        if sc.strategy in highlight_live:
            color, ls, lw, marker = highlight_live[sc.strategy]
            zorder, alpha = 5, 0.95
        elif sc.strategy in ("Price-Cascade", "kNN-semantic-cascade (within-task)"):
            color = _BLOCKED_BLUE if sc.strategy == "Price-Cascade" else "#CC79A7"
            ls, lw, marker, zorder, alpha = "--", 1.9, "o", 4, 0.88
        else:
            color, ls, lw, marker, zorder, alpha = _MUTED_GREY, ":", 1.1, ".", 2, 0.65

        ax.plot(
            xs,
            ranks,
            color=color,
            linestyle=ls,
            linewidth=lw,
            marker=marker,
            markersize=5.2 if zorder >= 4 else 3.5,
            alpha=alpha,
            zorder=zorder,
        )
        star = "*" if sc.counted_n is not None and sc.counted_n < sc.n_tasks * 0.7 else ""
        short_name = sc.strategy.replace(" (within-task)", " (wt)") + star
        ax.text(
            xs[-1] + 0.10,
            ranks[-1],
            f"#{ranks[-1]} {short_name}",
            va="center",
            ha="left",
            fontsize=6.8 if zorder >= 4 else 6.2,
            color=color if zorder >= 4 else "#666666",
            fontweight="bold" if sc.cls is StrategyClass.LIVE else "normal",
        )

    ax.set_xticks(xs)
    ax.set_xticklabels([r.short for r in REGIMES], fontsize=7.8)
    ax.set_yticks(list(range(1, n + 1)))
    ax.set_yticklabels([f"#{i}" for i in range(1, n + 1)], fontsize=7.5)
    ax.set_ylim(n + 0.5, 0.5)
    ax.set_xlim(-0.2, len(REGIMES) - 1 + 1.55)
    ax.set_ylabel("rank across committed strategies (#1 = best)", fontsize=8.3)
    ax.grid(axis="both", color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plot_frame.panel_label(ax, "B · rank stability across four priority regimes")


def _annotations(scores: list[StrategyScore]) -> Annotations:
    """Build dynamic subtitle facts, notes, caveat and counts from computed scores."""
    top = scores[0]
    live_scores = [s for s in scores if s.cls is StrategyClass.LIVE]
    best_live = live_scores[0] if live_scores else top
    af = next((s for s in scores if s.strategy == "Always-Frontier"), None)
    n_tasks = top.n_tasks
    facts = [
        f"{len(scores)} non-oracle strategies ranked over {n_tasks} scored tasks",
        f"Quality-First #1 overall: {top.strategy} ({top.cls.value}, "
        f"d={top.regime_totals['quality_first']:.3f})",
        f"best live: {best_live.strategy} (#{best_live.regime_ranks['quality_first']}, "
        f"d={best_live.regime_totals['quality_first']:.3f})",
    ]
    if af is not None and af.counted_n is not None:
        caveat = (
            f"Top overall ({top.strategy}) is {top.cls.value}; Always-Frontier* counts "
            f"{af.counted_n} of {af.n_tasks} paths (see Limits)."
        )
    else:
        caveat = (
            f"Top overall ({top.strategy}) is {top.cls.value}; check live rank before shipping."
        )

    notes = [
        f"{s.strategy} ({s.cls.value}): Quality-First #{s.regime_ranks['quality_first']} "
        f"(d={s.regime_totals['quality_first']:.3f}), Balanced #{s.regime_ranks['balanced']}, "
        f"Budget-Tight #{s.regime_ranks['budget_tight']}, "
        f"Latency-First #{s.regime_ranks['latency_first']}, "
        f"Naive-P #{s.naive_p_rank}"
        for s in scores
    ]
    return Annotations(
        subtitle_facts=tuple(facts),
        notes=tuple(notes),
        caveat=caveat,
        counts=(
            ("strategies", len(scores)),
            ("live_strategies", len(live_scores)),
            ("regimes", len(REGIMES)),
        ),
    )


def render(ctx: ctxmod.RoutingContext) -> Path | None:
    """Draw utopia_ranking.png — Quality-First decomposition plus 4-regime rank bump chart."""
    scores = compute_scores(ctx.rows)
    if len(scores) < 2:
        return None
    size = plot_frame.WIDE_TALL
    fig = plot_frame.new_figure(size)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    _draw_panel_a(ax_a, scores)
    _draw_panel_b(ax_b, scores)
    return plot_frame.save(
        fig,
        ctx.out_dir / "utopia_ranking.png",
        SPEC,
        extra=_annotations(scores),
        provenance=ctx.provenance(__name__),
        size=size,
    )
