---
title: Choosing a routing strategy
description: Compare 12 Shunt routing strategies across six Pareto axes and four priority regimes, inspect the 15-approach taxonomy, and pick router.strategy.
---

# Choosing a routing strategy

No single routing strategy sits on all six operational Pareto frontiers at once.
If you optimize strictly for **quality and cost**, Shunt's shipped default
(`session_cascade`) cuts total spend by **75.2%** against fixed-frontier on the
181-task corpus (`$23.40` vs `$94.37`, statistically indistinguishable pass rate
at `97.24%` vs `95.03%`, overlapping 95% CIs). If your deployment is **strictly
latency-bound** or **hard-capped on budget**, a different configurable mode wins.

!!! note "Scope caveats on the headline 75.2% figure"
    Two corpus qualifications govern every table below: **(1)** on the **74
    fully-measured (unimputed)** tasks where every model was run, the saving
    shrinks from `75.2%` to **~24%** (`$28.76` vs `$37.63`); **(2)** cascade
    rows are offline fresh-tree **best-of-N** replays (each escalated rung starts
    from a clean repo), whereas `always_frontier` is single-shot. See
    [Results](results.md) and [Escalation](escalation.md#offline-vs-live-cascade).

!!! tip "Interactive Strategy Explorer"
    Want to drag your own Quality / Cost / Latency / Tail weights and watch the
    strategy rankings update live? Open the standalone
    **[Interactive Strategy Explorer](assets/reports/strategy-explorer.html)**
    (single-file offline HTML with Dark/Light mode, live weight sliders, six
    Pareto planes, and the filterable 15-approach taxonomy).

## Quick selector by deployment priority

Four strategies are live and configurable through `router.strategy` today
(`LIVE_STRATEGIES` in `src/shunt/router/policy.py`). Pick the row that matches
your bottleneck:

| Priority regime | Live setting | Pass | Cost | Calls/t (Sess p95) | Best for |
|---|---|---:|---:|---:|---|
| **Quality + cost (default)** | `session_cascade` | **97.24%** | **$23.40** | 74.6 (7.0) | Frontier quality at a quarter of the bill; cache-safe |
| **Latency / round trips** | `always_frontier` | 95.03% | $94.37 | **33.8\*** (1.0) | Single-shot lowest round trips & lowest cost CV (`0.56`) |
| **Strict budget cap** | `always_cheap` | 75.14% | **$1.48** | 38.9 (1.0) | 64× cheaper vs frontier; ~22pp below default (~20pp below frontier) |
| **Opt-in semantic start** | `knn_semantic_cascade` | 97.24% | $26.88 | 71.0 (7.0) | Slightly fewer calls than default, costs `$3.48` more |

\* `Always-Frontier` carries partial counted-path coverage (`94` counted paths on the 181 scored tasks); see [Limits in `routing.md`](routing.md#fig-utopia-ranking) for its measured-only sensitivity.

```mermaid
flowchart TD
  Start["Choose router.strategy"] --> Q1{"Can you run your repo's<br/>test suite at session close?"}
  Q1 -- "No (no test signal)" --> Q2{"Hard budget ceiling<br/>or lowest latency?"}
  Q2 -- "Hard budget ceiling" --> AC["always_cheap<br/>($1.48 · 75.14%)"]
  Q2 -- "Lowest latency / single-shot" --> AF["always_frontier<br/>($94.37 · 95.03%)"]
  Q1 -- "Yes (verified outcomes)" --> Q3{"Prefer lowest bill<br/>or semantic opening pick?"}
  Q3 -- "Lowest bill (recommended)" --> SC["session_cascade (default)<br/>($23.40 · 97.24%)"]
  Q3 -- "Semantic warm-start" --> KSC["knn_semantic_cascade<br/>($26.88 · 97.24%)"]
```

## Copy-paste configuration

Start with `session_cascade` from inside your repository so Shunt can run your
test suite off the wire at session close:

```yaml
# Shipped default: cheap start + verified test escalation at session close
router:
  strategy: session_cascade
  capture:
    work_dir: /path/to/your/repo
```

To switch to another live mode, change only `router.strategy`:

```yaml
router:
  # Single-shot lowest round trips (Latency-First #1)
  strategy: always_frontier
  # strategy: always_cheap         # Strict budget cap (Budget-Tight #1)
  # strategy: knn_semantic_cascade # Opt-in kNN opening pick + ladder
```

See [Configuration](configuration.md) for full policy options and
[runnable strategy templates](https://github.com/KookaS/shunt/blob/main/examples/strategies/README.md).

## Why Pareto membership alone does not pick a winner

Plotting pass rate against **six** operational currencies — cache-aware cost,
counted provider calls, counted output tokens, p95 session tail, naive cost CV,
and naive p95 per-task bill — proves that no configurable strategy is optimal on
every axis ([`pareto_dimensions.png`](routing.md#fig-pareto-dimensions)):

- `Always-Frontier` and `kNN-semantic-cascade` each hold **5 of 6** live
  frontiers (missing only total cost).
- `Always-Cheap` and `Session-Cascade` each hold **3 of 6** live frontiers.

Even measuring raw Euclidean distance to those 2D Pareto polylines ("Naive-P")
distorts quality-first decisions:

1. **Extreme low-quality points look zero-distance.** `Always-Cheap` sits on
   the Cost, Output Tokens, and Cost p95 frontiers (`distance = 0.00`), despite
   trailing the top pass rate by 22.1 percentage points.
2. **Correlated axes double-count quality and rank inversions creep in.** On
   live-frontier count and Naive-P distance alone, `kNN-semantic-cascade`
   (`$26.88`, `#3`) outranks cheaper `Session-Cascade` (`$23.40`, `#4`) at
   identical `97.24%` quality.

## Constrained Utopia-Distance across four priority regimes

To compare every strategy honestly without rewarding 22pp quality drops, Shunt
scores all 11 committed non-oracle strategies by **Constrained
Utopia-Distance** — weighted min-max normalized shortfall from the ideal point
`z*` (computed over the 11 committed non-oracle strategies) across four grouped
objective dimensions:

1. **Quality + convex floor** — linear pass-rate shortfall from `Q_max`
   (`97.24%`) plus a convex penalty (`0.50 × excess^1.5`) below `Q_max − 3.0 pp`
   (`94.24%`).
2. **Log-Cost** — normalized `log10(TotalCost_cacheaware)`.
3. **Latency proxies** — equal blend of counted `CallsPerTask` and
   `OutTokPerTask` (countable latency drivers, not wall-clock stopwatch timings).
4. **Tail risk** — equal blend of `sessions_p95` and naive `cost_p95`.

![Constrained Utopia-Distance ranking across four priority regimes](assets/figures/routing/utopia_ranking.png)

Full figure reading notes, definitions, and limitations are byte-locked in
[`routing.md#fig-utopia-ranking`](routing.md#fig-utopia-ranking).

### All 12 benchmarked strategies compared

Metrics below are from
[`strategy_summary.csv`](https://github.com/KookaS/shunt/blob/main/benchmark/routing/reports/strategy_summary.csv)
(181 scored SWE-bench Verified tasks; full p95 bill tail and 6-axis distances
are in the [Interactive Strategy Explorer](assets/reports/strategy-explorer.html)).

| Rk | Strategy | Class | Pass | Cost | QF Dist | Bal/Bud/Lat |
|---:|---|---|---:|---:|---:|---:|
| #1 | Price-Cascade | blocked | 97.24% | $22.27 | **0.2791** | #1/#4/#3 |
| #2 | kNN-sem-cascade (wt) | blocked | 97.24% | $25.47 | 0.2839 | #2/#5/#2 |
| #3 | Always-Frontier\* | **live** | 95.03% | $94.37 | 0.3520 | #5/#11/#1 |
| #4 | Session-Cascade | **live** | 97.24% | $23.40 | **0.3661** | #6/#6/#8 |
| #5 | kNN-sem-cascade | **live** | 97.24% | $26.88 | 0.3665 | #9/#9/#7 |
| #6 | Diff-Band-cascade | blocked | 97.24% | $23.70 | 0.3669 | #7/#7/#9 |
| #7 | kNN-diff-cascade | blocked | 97.24% | $23.70 | 0.3669 | #8/#8/#10 |
| #8 | Always-Cheap | **live** | 75.14% | $1.48 | 0.5734 | #3/#1/#4 |
| #9 | kNN-difficulty | control | 75.14% | $1.77 | 0.5844 | #4/#2/#5 |
| #10 | kNN-semantic | control | 76.80% | $5.70 | 0.6107 | #10/#3/#6 |
| #11 | kNN-sem-tier | blocked | 66.30% | $7.84 | 0.9329 | #11/#10/#11 |
| — | Oracle | bound | 97.24% | $14.75 | *bound* | *unreachable* |

!!! warning "Partial-coverage sensitivity on Always-Frontier"
    `Always-Frontier` has counted paths on `94` of the `181` scored tasks (`87`
    imputed passes). If `Always-Frontier` is scored at its measured-only pass
    rate (`90.4%`) instead of the imputed corpus pass rate (`95.03%`), it drops
    below the quality floor and falls from `#3` to `#7` overall, while
    `Price-Cascade` stays `#1` and `Session-Cascade` becomes the top live
    strategy under Quality-First weights.

## Why Shunt ships a verification cascade instead of a codebase scanner

Beyond the 12 strategies above, we surveyed **15 state-of-the-art approaches**
for codebase-aware routing across static retrieval, program analysis,
recommender systems, prompt augmentation, and parametric memory, then tested
the viable static scanners on 500 SWE-bench Verified tasks:

| Approach family | Class | Status | Evidence summary |
|---|---|---|---|
| **Verification-driven escalation cascade** | Cascade | **Shipped** | `session_cascade` saves `75.2%` live; `Price-Cascade` ranks `#1` overall (`0.2791`). |
| **Passive wire-payload metadata (`<1 ms`)** | Class A | Insufficient | Best static baseline (`0.571` LORO AUROC), zero I/O, still far below the `0.76+` deferral bar. |
| **BM25 + QPP, dense RAG, AST PageRank, git churn, fused meta-ranker** | Class A | **Falsified** | Repaired scanners reached `79.8%` BM25 R@5 and `99.0%` `src/`/`lib/` AST resolution (`99.7%` pooled), yet `0/23` cleared null (`p95 = 0.636`). |
| **Agentic scout + advisory localization handoff** | Class B | **Quarantined** | 20-task live pilot invalidated by model alias rerouting, container internet leakage, and 1-task ceiling. |
| **Bazel/Ekstazi build DAGs & DB/IaC lineage** | Class A | Untested | Relevant only where compiled build graphs or explicit SQL/IaC lineage exist. |
| **SPLADE, ColBERTv2, DLRM, long-context stuffing, Repo-LoRA** | Class A/B/C | Excluded | Violate local proxy CPU/RAM budgets, cheap-tier economics, or black-box API boundaries. |

See [Research log](research-log.md#static-codebase-context-routing-falsified-at-500-tasks)
for the complete negative result, headroom sensitivity, and the six
prerequisites required before any future Class B localization rerun.
