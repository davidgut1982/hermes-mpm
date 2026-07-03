# hermes-mpm — Orchestration & Efficiency Roadmap

> Improvement backlog for multi-agent orchestration, routing efficiency, and
> Mixture-of-Agents (MoA) integration. Derived from a code + live-telemetry
> analysis on **Hermes v0.18.0 / Python 3.13** (2026-07-03).
>
> **Guiding lens:** the live engine is the *lean model* (stock upstream + a small
> curated patch set + this plugin). **Plugin-only changes are free; engine-touching
> changes cost a carry-forward patch** (see `/opt/hermes/home/.hermes/CARRY_FORWARD.md`).
> Prefer plugin-only wins; weigh engine changes against upgrade friction.

## Current state (baseline, measured)

- **Routing** is a deterministic keyword classifier → 5 tiers → models
  (`routing.py::classify`). Precedence: `/tier` prefix > platform(cron) >
  profile-map > complexity-keyword up-route > simplicity down-route > default.
- **Parallelism is shallow:** live batch rate **~24%** (≈3 of 4 tool-turns fire a
  single tool then wait). Concurrent delegation only happens *within one
  `delegate_task` call* (`ThreadPoolExecutor`, max 3); across turns it is serial.
- **`MAX_DEPTH=1`** (engine `delegate_tool.py`) hard-caps trees — no
  planner→orchestrator→leaf topologies.
- **Telemetry is write-only:** `runs` / `turn_batches` capture durations, batch
  sizes, and timeouts (3 runs silently hit the 300s ceiling) but **nothing reads
  them back** into routing/model decisions. `batch_count`, real `profile`, and
  token/cost columns are dead/NULL.
- **MoA exists in the engine** (`agent/moa_loop.py`: concurrent reference models +
  aggregator; `hermes moa` CLI) but **the plugin uses it zero times.**

## Theme 1 — Multi-orchestration

| # | Improvement | Effort | Touches |
|---|---|---|---|
| 1 | **DAG delegation** — add `depends_on` to `delegate_task` tasks; hold a task until its deps resolve → true fan-out/fan-in in ONE llm call instead of manual cross-turn sequencing | M | engine |
| 2 | **Coalesce single-task delegations** — a `pre_tool_call` hook merges N one-task `delegate_task` calls in a turn into one parallel batch (recovers the 24% batch-rate loss) | M | plugin |
| 3 | **Per-profile `MAX_DEPTH`** (currently hard 1) — unlock planner→domain-orchestrators→leaves | S | engine |
| 4 | **Truly non-blocking `background=True`** — return a handle immediately; the existing async-complete `pre_llm_call` hook injects results later (today it still joins internally) | M | engine |
| 5 | **Cache `_load_profiles()`** — reloaded from disk per child today; make it a load-time singleton with TTL | S | plugin |
| 6 | **Shared scratchpad** — thread-safe per-`session_id` result bus so siblings/later turns can read prior sub-results | M | plugin |

## Theme 2 — Efficiency (getting things done)

### 2a. Routing accuracy (all plugin-only, HIGH impact / LOW effort)
- Expand `DEFAULT_COMPLEXITY_KEYWORDS`: add `compare, research, analyze, evaluate,
  recommend, tradeoff, versus, pros and cons, difference between`.
  *Fixes the observed under-route:* "research top 5 vector DBs, compare tradeoffs,
  recommend one" currently → `main` instead of `strong`.
- Add cardinality/enumeration regex (`top \d+`, `\d+ (options|ways|reasons)`) →
  up-route enumeration tasks.
- Word-boundary matching (today `kw in text`: `"list"` matches "checklist",
  `"debug"` matches "debugger").
- Add `think` and `search` to `DEFAULT_PROFILE_TIER_MAP` (their YAML declares
  strong models but routing overrides to `main`).
- Use long length (>~1200 chars) as a *positive* complexity signal, not just a
  simplicity gate.

### 2b. Close the telemetry feedback loop (plugin-only)
- Route on live `batch_stats`/duration: down-route profiles that always finish
  cheap; **up-route or temporarily blacklist profiles whose timeout rate spikes**
  (3 silent 300s kills exist today).
- Timeout early-warning at ~80% of the ceiling → escalate/trim before the hard kill.
- Fix dead columns: write `batch_count`; record the real archetype in `profile`
  (currently mirrors `role`, always `leaf`); add `input_tokens`/`output_tokens`
  → enables cost-aware auto-downgrade.

## Theme 3 — Mixture of Agents (MoA)

MoA is a **near-free win**: the routing `pre_llm_call` handler already returns a
`{model, provider}` bundle, and the engine already interprets
`{provider: "moa", model: "<preset>"}`. So most of this is **plugin-only config**.
*(Verify the `{provider:"moa"}` bundle path end-to-end before building.)*
MoA fans out reference models concurrently + an aggregator synthesizes; its
turn-scoped cache means references run **once per user message** (not per tool
loop), so overhead on long agentic tasks is bounded.

| # | Opportunity | Value | Effort |
|---|---|---|---|
| 1 | **`ensemble` tier** — route only `max`/`engineer`/`debugger` work to a MoA preset (~3–5× cost, +10–30s, only on the hardest turns) | High | S–M, plugin |
| 2 | **`/tier moa` explicit override** for power users | Med | S, plugin |
| 3 | **Per-profile `moa_preset`** (engineer → code ensemble, ops → another) | Med | S, plugin |
| 4 | **MoA-as-aggregator for parallel sub-agent results** (diverse-draft → synthesize) — where MoA + orchestration combine | High | M, plugin+engine |
| 5 | **MoA trace → lore KB ingestion** (`moa_trace.py` JSONL) — build a reasoning dataset, zero latency cost | Low | S, plugin |

**When NOT to use MoA:** cheap/free tiers, latency-sensitive (voice/dashboard),
tool-heavy turns (references can't call tools), short well-specified requests.

## Recommended sequencing

1. **Quick-win routing pack** (plugin-only, one sitting, low risk — strong test
   coverage exists): 2a items. Fastest visible improvement.
2. **MoA `ensemble` tier + `/tier moa`** (plugin-only): highest quality-per-effort.
   Verify the `{provider:"moa"}` bundle path first.
3. **Telemetry feedback loop** (plugin-only): 2b. Turns existing data into
   adaptive behavior.
4. **Structural orchestration bets** (engine, new carry-forward patches): DAG
   delegation, per-profile `MAX_DEPTH`, non-blocking background. Highest ceiling,
   but each adds an upstream-divergence patch — weigh against the lean model.

## Speed / Latency backlog (round 2 — 2026-07-03)

> Second analysis pass, focused purely on **speed** (latency/throughput). New levers,
> not duplicating the themes above. Most are **plugin-only**. Ranked within each cluster.

### A. Provider-latency / rate-limit avoidance — HIGHEST (observed minutes/turn lost)
**Evidence:** the live gateway journal logged **196 rate-limit/backoff events in 24h**, many
at **26–30s** each. Free tiers route to rate-limited `:free` OpenRouter models
(`routing.py:78-86`); the engine honors OpenRouter `Retry-After` up to 600s
(`conversation_loop.py:3978`) and restarts each turn cold on the free primary.
- **A1 (plugin, top):** cross-turn free-model **cooldown tracker** — a `{model → cooldown_until}`
  map updated on every 429; at `pre_llm_call`, if the chosen model is hot, return the
  next-tier bundle instead. Mirrors `agent/nous_rate_guard.py` for `:free` models. **Saves 14–90s/turn.**
- **A2 (plugin, 1-line):** reorder `free_background` fallbacks so the **paid** `qwen3-235b`
  comes *before* `gpt-oss-120b:free` (`routing.py:80`) — stops the free→free 429 cascade. Saves up to 90s.
- **A3 (config):** `api_max_retries: 0` for free-primary tiers → immediate fallback, no backoff sleep. Saves 14–30s.
- **A4 (engine):** sticky fallback across turns (don't restart cold on the free primary); ignore `Retry-After` for `:free` models and fail over instantly.

### B. Fast-path / short-circuit expansion — eliminate whole LLM round-trips
Current 0-LLM fast-paths (`intent.py`): weather, time/date/day, disk-free, service-status (gateway unit only).
- **B1 (plugin):** **response cache** for repeated / near-identical goals — normalize goal, look up recent
  `done` runs (`goal+summary` already in `runs_db`) within a TTL, return `{final_response}`. Telemetry shows exact-repeat goals.
- **B2 (plugin):** multi-city weather **inline loop** (`weather_core` is stdlib) — currently spawns a subagent = 1 LLM call.
- **B3 (plugin):** expand the service allow-list (`_UNIT_ALIASES`, `intent.py:174`) beyond `hermes-gateway`
  (dashboard, litellm, lore, postgres) — the fast-path exists, it just rejects unknown units.
- **B4 (plugin):** detect under-specified `"execute N parallel <kb|web> lookups"` subagent goals →
  return a clarification with **0 LLM** instead of 1–3 wasted back-and-forth turns.
- **B5 (plugin proto):** simple math / unit-conversion short-circuit (safe evaluator).

### C. Prompt / context token reduction — every turn
Injection is **cache-safe** today (plugin appends to the END of the user message, not the system prefix —
`conversation_loop.py:831`), so these are pure token/TTFT wins:
- **C1 (plugin):** gate `_AXI_CHEATSHEET` on message length like `_DECOMPOSE_HINT` already is —
  saves **~449 tokens** on every short/conversational turn ("yes", "go ahead"). Fires unconditionally today (`__init__.py:705`).
- **C2 (plugin):** session-scoped **injection latch** — inject the decompose/cheatsheet hints only for the
  first N turns, then suppress once the model has them. **~769 tokens/turn** after warmup.
- **C3 (plugin):** pass `profile=` into the `pre_llm_call` invocation (`turn_context.py:354`) so `classify()`
  hits the profile→tier map directly and skips the keyword scan (speed + routing precision).

### D. Hot-path / concurrency micro-wins — small each, compound under fan-out
- **D1 (plugin):** persistent **WAL sqlite connection** in `runs_db` (replace ~100+ per-write open/close
  cycles per complex session, `runs_db.py:187`). Saves 0.5–2s/session.
- **D2 (engine):** cache `load_config()` in `delegate_tool` — a 3-child batch pays **7–10 YAML parses** today (`delegate_tool.py:3262`).
- **D3 (plugin):** merge the two `post_api_request` telemetry writes into one transaction (`__init__.py:366`).
- **D4 (engine):** reuse one per-batch timeout executor instead of N ephemeral ones (`delegate_tool.py:1938`); `lru_cache` toolset-name lookups.

### First strikes (best speed-per-effort, all plugin-only)
**A2** (1-line fallback reorder) → **A1** (cooldown tracker) → **C1** (cheatsheet gate) → **B1** (response cache).
A-cluster attacks the 196 daily backoff events directly; C1 is a trivial token win on every short turn.

## Notes / provenance

- Analysis pass: 4 parallel research agents over `routing.py`, `delegate_tool.py`
  (engine), `moa_loop.py` (engine), `runs_db.py`, `__init__.py`, plus live
  `mpm_runs.db` (batch rate 24%, 42 runs, 3 timeouts).
- File:line citations for each finding are in the session transcript that
  produced this doc.
