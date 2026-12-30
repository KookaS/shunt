<!--
  README charter — what belongs on this page.

  This page is the pitch, not the paper. Someone with no machine-learning
  background should understand what Shunt is, and why it is worth their time,
  before the first scroll ends. Write for them; the experts have docs/.

  - Sell the project. Lead with the result. Method and caveats come after it,
    never before it.
  - Keep it short. If a section could be a link into docs/, make it a link.
    Length here is a cost paid by every visitor.
  - Do not bombard with numbers. Keep confidence intervals for the headline and
    its baseline and nowhere else; no AUROC, R-squared, permutation nulls or
    p-values on this page.
  - Publish the negative results, briefly. Cutting is the default (<~350 lines).
-->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/lockup-brand-dark.svg">
    <img alt="SHUNT — cache-safe LLM routing from verified outcomes" src="docs/assets/lockup-ink-light.svg" width="380">
  </picture>
</p>

<p align="center">
  <b>Open-source, self-hosted LLM router. One cheap model for routine work,
  a frontier model for the hard tail — decided from your own passing tests.</b>
</p>

<p align="center">
  <a href="https://kookas.github.io/shunt/"><img src="https://img.shields.io/badge/docs-kookas.github.io%2Fshunt-blue" alt="Docs"></a>
  <a href="https://kookas.github.io/shunt/assets/reports/strategy-explorer.html"><img src="https://img.shields.io/badge/explorer-interactive_pareto-009E73" alt="Interactive Strategy Explorer"></a>
  <img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License">
  <img src="https://img.shields.io/badge/status-pre--alpha-orange" alt="Status">
  <img src="https://img.shields.io/badge/telemetry-none-brightgreen" alt="Telemetry">
</p>

<p align="center">
  <picture>
    <source srcset="docs/assets/routing.webp" type="image/webp">
    <img src="docs/assets/hero.svg" alt="Agentic platforms (Claude Code, Cursor, opencode, n8n) route through Shunt to model providers (DeepSeek, OpenAI, Claude)" width="840">
  </picture>
</p>

---

## Why Shunt

Most coding-agent tasks are routine and finish cleanly on a cheap open-weight
model. A hard minority genuinely need a frontier model. Paying frontier prices
for every turn overpays on three tasks out of four; running cheap everywhere
stalls on the hard tail.

Shunt sits locally between your agent and your model API behind a single base
URL. It locks one model per session (preserving prompt caches), re-runs your
repository's test suite when a session closes, and climbs to a stronger model
only when verified failures repeat.

<table width="100%">
  <tr>
    <td width="50%" valign="top">
      <strong>Headline result (181 SWE-bench tasks)</strong><br><br>
      • <b>$23 vs $94</b> cache-aware cost at equal pass rate (<code>97.2%</code> vs <code>95.0%</code>, overlapping 95% CIs).<br>
      • <b>Cache-safe by construction:</b> one model decision per session boundary, never mid-turn.<br>
      • <b>Honest negative results:</b> prompt embeddings and static codebase scanners did no better than chance on turn 1; the saving comes from verified escalation.
    </td>
    <td width="50%" valign="top">
      <strong>Four configurable strategies</strong><br><br>
      • <b><code>session_cascade</code></b> (default): start cheap, escalate on repeated test failure.<br>
      • <b><code>always_frontier</code></b>: single-shot lowest round trips when latency dominates.<br>
      • <b><code>always_cheap</code></b>: strict budget cap (64× cheaper vs frontier; ~22pp below default, ~20pp below frontier).<br>
      • <b><code>knn_semantic_cascade</code></b>: opt-in neighbourhood start + escalation ladder.
    </td>
  </tr>
</table>

---

## Measured results

Left to right is total spend over 181 SWE-bench-Verified tasks; up is pass rate
judged by each repository's own test suite. Cheap is left, good is up.

![What each approach costs against how many tasks it finishes](docs/assets/figures/routing/cost_quality_headline.png)

Read the default against always-frontier: **$23 against $94, at the same pass
rate.** The two quality figures carry 95% confidence intervals of 94.5–99.5% and
91.7–97.8%, which overlap — same quality, a quarter of the bill.

| Strategy | Pass rate | Total cost (181 tasks) | Configurable today |
|---|---:|---:|---|
| `Oracle` *(hindsight bound)* | 97.2% | $15 | No (unreachable bound) |
| **`session_cascade` *(default)*** | **97.2%** | **$23** | **Yes (`router.strategy`)** |
| `knn_semantic_cascade` *(opt-in)* | 97.2% | $27 | Yes (`router.strategy`) |
| `always_frontier` | 95.0% | $94 | Yes (`router.strategy`) |
| `always_cheap` | 75.1% | $1.48 | Yes (`router.strategy`) |

Dollars are not the only currency. Twelve strategies are drawn across **six**
axes — dollars, provider calls, tail sessions, output tokens, cost
predictability (CV), and worst-case per-task bill (p95) — while only the four
configurable strategies enter the live frontiers, and **nothing wins all six**.
`always_frontier` and `knn_semantic_cascade` each hold 5 of 6 live frontiers;
the default `session_cascade` holds 3 of 6 (dollars, session tail, and bill
tail).

![Twelve routing strategies plotted against six different cost axes, with a matrix showing which strategy is on which frontier](docs/assets/figures/routing/pareto_dimensions.png)

Explore all four priority regimes (`Quality-First`, `Balanced`, `Budget-Tight`,
`Latency-First`) in **[Choosing a strategy](docs/choosing-a-strategy.md)** or
drag custom weights in the **[Interactive Strategy Explorer](https://kookas.github.io/shunt/assets/reports/strategy-explorer.html)**.
Full tables and methodology: [docs/results.md](docs/results.md) ·
[docs/routing.md](docs/routing.md) ·
[docs/benchmark.md](docs/benchmark.md).

---

## Quick start

> [!IMPORTANT]
> Start `shunt` from inside the repository you are working on (or pass `--work-dir`).
> Shunt escalates from off-wire test re-runs; without a testable repo, `session_cascade`
> never climbs past the cheap model. Point it only at a repository you trust to execute tests.

```bash
git clone https://github.com/KookaS/shunt.git
cd shunt && pip install -e .    # source install — not yet on PyPI
cd /path/to/your/repo
shunt doctor                    # prints effective config and whether escalation can run
shunt
```

Then point your agent at the local proxy:

```bash
# Claude Code / Anthropic-wire clients
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080

# opencode / aider / Continue / OpenAI-wire clients
# base_url = http://127.0.0.1:8080/v1
```

Copy-paste agent configs and a zero-spend dry-run handshake live in
[`examples/integrations/`](examples/integrations/README.md); runnable strategy
templates live in [`examples/strategies/`](examples/strategies/README.md).

<details>
<summary><strong>Docker quick start</strong></summary>

```bash
docker build -t shunt-router .
docker run -p 127.0.0.1:8080:8080 --env-file .env shunt-router
```

</details>

---

## How it works

Two decisions happen at clean boundaries — never mid-turn — so prompt caches
stay intact. A default install (`session_cascade`) skips the **Routing (opt-in)**
track completely and relies strictly on the **Escalation (default)** track.

```mermaid
flowchart LR
  subgraph E["Escalation — at session close (default)"]
    direction LR
    E1["Repo test suite<br/>off the wire"] --> E2["classify, confirm,<br/>key failure"] --> E3["same key repeated<br/>in window?"] --> E4["raise effort,<br/>then model rank"]
  end
  subgraph R["Routing — once, on turn 1 (opt-in)"]
    direction LR
    R1["Task text"] --> R2["embed &amp; kNN over<br/>verified outcomes"] --> R3["lock model<br/>for session"]
  end
```

<p align="center">
  <img src="docs/assets/route/map.svg" width="820"
       alt="A task starts on DeepSeek v4, meets repeated test failures, and reroutes at a session boundary onto a stronger model until tests pass.">
</p>

<details>
<summary><strong>Supported test runners (15 auto-detected) &amp; inspection CLI</strong></summary>

[![pytest](https://img.shields.io/badge/pytest-3776AB?logo=python&logoColor=white)](docs/escalation.md)
[![jest · vitest](https://img.shields.io/badge/jest%20%C2%B7%20vitest-F7DF1E?logo=javascript&logoColor=black)](docs/escalation.md)
[![go test](https://img.shields.io/badge/go%20test-00ADD8?logo=go&logoColor=white)](docs/escalation.md)
[![cargo test](https://img.shields.io/badge/cargo%20test-000000?logo=rust&logoColor=white)](docs/escalation.md)
[![Maven · Gradle](https://img.shields.io/badge/Maven%20%C2%B7%20Gradle-ED8B00?logo=openjdk&logoColor=white)](docs/escalation.md)
[![dotnet test](https://img.shields.io/badge/dotnet%20test-512BD4?logo=dotnet&logoColor=white)](docs/escalation.md)
[![RSpec](https://img.shields.io/badge/RSpec-CC342D?logo=ruby&logoColor=white)](docs/escalation.md)
[![PHPUnit](https://img.shields.io/badge/PHPUnit-777BB4?logo=php&logoColor=white)](docs/escalation.md)
[![GoogleTest](https://img.shields.io/badge/GoogleTest%20%C2%B7%20CTest-00599C?logo=cplusplus&logoColor=white)](docs/escalation.md)
[![XCTest](https://img.shields.io/badge/XCTest-F05138?logo=swift&logoColor=white)](docs/escalation.md)
[![+5 more](https://img.shields.io/badge/%2B5_more-bats%20%C2%B7%20prove%20%C2%B7%20testthat%20%C2%B7%20ExUnit%20%C2%B7%20hspec-lightgrey)](docs/escalation.md)

Run `shunt escalate` to inspect the live failure window, current rung, and next
escalation directive ([docs/configuration.md](docs/configuration.md)).
Deep dives: [routing](docs/routing.md) · [escalation](docs/escalation.md) ·
[feedback loop](docs/feedback.md).

</details>

---

## What doesn't work yet

We publish our negative results beside our wins. Do not quote the headline
savings without these four qualifications:

> [!NOTE]
> **Imputation inflates the headline saving.** About a third of the 181-task matrix
> is monotone-imputed (`pass=True`). On the 74 tasks where every cell was genuinely measured, <!-- frozen-value: n=74, date=2026-08-11, run=49b8362 -->
> `session_cascade` costs `$28.8` vs always-frontier's `$37.6` — **~24% cheaper, not 75%**.
> The ordering survives; the magnitude shrinks.

- **Prompt embeddings and static codebase scanners do not beat chance on turn 1.**
  Both prompt-only kNN and 23 repaired static codebase-scanning specs (BM25,
  dense code RAG, AST import PageRank, git churn across 500 tasks) did no better
  than chance. A perfect difficulty predictor is worth at most ~$7 on a $94
  base; the saving comes from the escalation ladder.
- **Retry cascades are best-of-N while always-frontier is single-shot.** Cost
  totals are honest (every attempt is billed), while pass rates flatter retries.
  The benchmark also replays from a clean slate rather than inherited live edits
  ([offline vs live divergence](docs/escalation.md)).
- **The pre-registered gate failed and the escalation trigger is still coarse.**
  The opt-in routing model (`knn_semantic_cascade`) costs about `$3.50` more
  than `session_cascade` for identical quality, and the make-or-break live gate
  remains untested.

<details>
<summary><strong>Full scope, assumptions, retracted claims &amp; roadmap</strong></summary>

- **Retracted claims & audit trail:** We audited our own benchmark and retracted
  three earlier measurement artifacts, plus quarantined a 20-task
  prompt-augmentation localization pilot after catching upstream model
  substitution and open-internet container leakage ([docs/research-log.md](docs/research-log.md)).
- **Known limits:** Software-engineering repos with deterministic tests only;
  no mid-session switching; assumed 90% cache-hit rate behind cache-aware totals;
  an empty kNN neighbourhood looks identical to a confident one outside `shunt explain`.
- **Roadmap:** Stronger trajectory-level escalation models
  ([docs/escalation-claim.md](docs/escalation-claim.md)),
  more distinct benchmark challenges beyond 152 clustered tasks, logged
  randomised escalation for off-policy evaluation, and non-SWE verifiers.

</details>

---

## Contributing & license

Ideas on **early failure detection** in agent trajectories or **new routing
signals** are the highest-value contributions right now. Open an issue or PR
under the [DCO](CONTRIBUTING.md) — architecture lives in
[docs/architecture.md](docs/architecture.md).

Licensed under **[Apache-2.0](LICENSE)** (patent grant included, never gated on
routing quality).
