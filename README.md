# hermes-mpm

Multi-agent profile management (MPM) plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent).

**Targets hermes-agent v1.1** (tested against v1.1.1, unmodified). Specialist
subagent routing, a parallel orchestrator, a review gate and run tracking on top
of the shipped profile set. It does not support older Hermes releases.

## Capabilities

- **Subagent routing** (`__init__.py`, `stock.py`) — a `tool_request` middleware
  reads each `delegate_task` goal and, when exactly one keyword profile matches
  and a delegation option of that name is configured, sets `option` on the task.
- **Parallel orchestrator** (`orchestrator.py`) — the `hermes_mpm_orchestrate`
  tool fans caller-supplied subtasks out to agent profiles **in parallel** via
  one batched `delegate_task` call (native ThreadPoolExecutor), instead of N
  serial delegations.
- **Slash commands** (`intent.py`) — `/weather`, `/time`, `/diskfree` and
  `/svcstatus` answer without a model. Plain-language messages go to the model.
- **Lore grounding** (`lore_gate.py`) — a `pre_llm_call` hook searches the
  Lore knowledge base (`lore-axi`) before every substantive turn on a platform
  other than `cli`/`local`, and on every subagent turn, and injects the hits
  as context. On by default; one `kb-search` plus up to `max_results` `kb-get`
  network calls per uncached query (see `lore_gate.*` below).
  `lore_gate.enabled: false` turns it off.
- **Review gate** (`gate/`) — a fail-closed, independent reviewer for
  high-impact `delegate_task` calls (see `review_gate.*` below).
- **Pipeline tools** (`pipeline.py`, `hard_gate.py`) — six `pipeline_*` tools
  track a bug fix through six phases; for `code`-layer changes the qa gate
  is enforced by `no-mistakes`, not self-reported evidence (see
  [Pipeline hard gate](#pipeline-hard-gate-no-mistakes)).
- **Profiles** (`profiles.py`) — ships the default set of 22 agent archetypes.
- **Run tracking** (`runs_db.py`) — every subagent delegation (sync +
  async/background) is recorded to a durable SQLite DB so `hermes mpm runs` can
  answer "what ran / is running / crashed" across gateway restarts.
- **Batch telemetry** (`runs_db.py`) — a `post_api_request` hook records each
  LLM turn's assistant tool-call count (main agent + every subagent) so
  `hermes mpm parallelism` can answer "is parallelism working?" — the fraction
  of tool-emitting turns that batched more than one call — from a durable
  SELECT/GROUP BY, not a fragile classifier.
- **CLI** — `hermes mpm list-profiles`, `hermes mpm routing "<msg>"`
  (dry-run classifier), `hermes mpm gate-status` (static review-gate check:
  labs, `cross_lab_guard`, exit 0 on OK/DISABLED), `hermes mpm runs`
  (tracked-run table), and `hermes mpm parallelism` (tool-call batch rate,
  overall + per-model).
- **Dashboard panel** (`dashboard/`) — an "MPM Runs" tab for the Hermes
  dashboard that surfaces the same run history in the browser via a
  **read-only** API, so an operator can watch live/finished subagent runs
  without the CLI.

## Requirements on v1.1

The plugin needs the `advanced-delegation` plugin, which provides
`delegation.backend: model_map`. Without it `delegate_task` runs unchanged and
`hermes_mpm_orchestrate` returns an error saying what is missing.

```yaml
plugins:
  enabled: [advanced-delegation, hermes_mpm]

delegation:
  backend: model_map
  backends:
    model_map:
      options:                 # the only names the plugin will use
        - name: engineer
          description: Write, refactor and review code.
          provider: openrouter
          model: deepseek/deepseek-v4-pro
          instructions: You are a software engineer. Verify before reporting.
          toolsets: [file, terminal]
```

- A task with no `option` runs on the parent's model and tools, unless you set
  `delegation.backends.model_map.default`.
- A toolset name the host does not know is dropped without a warning.
- If a matched option cannot start (its toolsets are not available to the
  session, or its provider has no API key), the plugin leaves the call as it
  was and logs a warning naming the option and the reason. If that option is
  named on a task, or in `hermes_mpm_orchestrate`, the host refuses the task.
  A child only gets toolsets the parent session has too.
- An `option` outside `tasks` is ignored by the host; the plugin rewrites a
  single-`goal` call into a one-entry `tasks` list when it routes it.

## Differences from the pre-1.1 plugin

- The session's own model is never changed. v1.1 ignores a model returned by
  `pre_llm_call`, so `follow_default_model: false` only logs a warning.
  `hermes mpm routing` remains as a dry run of the classifier.
- Messages are no longer answered before the model is called; v1.1 has no way to
  do that from this hook. Use the slash commands.
- Background delegation completions are not recognised by the per-turn hints
  (also true of earlier releases).

## Install (into a Hermes venv)

```bash
pip install -e .
```

Enable + configure in `config.yaml` (see the table below and
`config.example.yaml`). Confirm with `hermes plugins list` and
`hermes mpm routing "is plex up?" --platform telegram`.

## Configuration (`hermes_mpm` block)

See `config.example.yaml` for a complete example.

| Key | Purpose |
|-----|---------|
| `tiers.main.model` | The model your session runs on. The review gate needs it: with no value, **every `delegate_task` call is blocked** unless `review_gate.cross_lab_guard` is `false`; with a value from the reviewer's lab, blocked too under the same rule. |
| `review_gate.*` | Independent reviewer for high-impact delegations. On by default. It may BLOCK the call or TIGHTEN it: each added constraint is appended (never a rewrite) to the dispatched task's `context`, or to its `goal` when `context` is empty, so the child receives it. It never grants tools or permissions. |
| `review_gate.cross_lab_guard` | Default `true`: a reviewer from the same vendor lab as `tiers.main.model` — or an unknown `tiers.main.model` — forces fail-closed. Set `false` to allow a same-lab reviewer (e.g. z.ai GLM reviewing GLM) — you lose reviewer independence. |
| `lore_gate.*` | Automatic Lore grounding before each substantive turn (all platforms except `cli`/`local`) and on every subagent turn: runs `lore-axi kb-search`, then up to `max_results` (default 5) `kb-get` calls — each a network call to the Lore service, together bounded by `total_timeout` — and injects up to `max_content_chars` (2400; `max_entry_chars` 800 each) as context. On by default; `enabled: false` turns it off. `skip_platforms` (default `[cli, local]`; `[]` grounds every platform, cli/local included), `min_query_length` (12), `search_timeout` 10s, `get_timeout` 5s, `total_timeout` 15s for search + gets, `negative_ttl` 60s (how long a miss or failed search is remembered before retrying). |
| `runs.retention_days` | Run history kept (default 30; `<=0` keeps all). |
| `tiers`, `profile_tier_map`, `platforms`, keyword lists | Used only by the `hermes mpm routing` dry run. |

## Orchestrate tool

`hermes_mpm_orchestrate({goal, subtasks: [{profile, goal, context?}, ...]})`
validates the subtasks (non-empty; each needs a `goal` and a `profile` that is a
configured delegation option), then
runs each subtask through the review gate before dispatch — the internal fan-out
bypasses the engine's `pre_tool_call` hook, so the tool applies the same verdict
logic itself. Surviving subtasks go out in one batched `delegate_task` with
`role: leaf`; any gate-blocked subtasks are reported back in a `blocked` array
alongside the aggregated result. If every subtask is blocked, nothing is
dispatched and the tool returns `{"error": ..., "blocked": [...]}`. v1 is
caller-supplied subtasks (no LLM decomposition).

## Pipeline hard gate (no-mistakes)

Six `pipeline_*` tools — `init`, `transition`, `record_evidence`,
`verify_gate`, `status`, `recover` — track a bug fix in memory per `task_id`
through six phases: research, code-analysis, implementation, code-critic,
qa, documentation. `pipeline_init` requires `change_layer` (`code`, `config`,
`prompt` or `skill`); `code` also requires `repo_path`, a git repository
with a `no-mistakes` gate (`no-mistakes init`). For a `code`-layer change the
qa gate is enforced by `no-mistakes`, not by self-reported evidence:

- `pipeline_verify_gate` at qa runs `no-mistakes axi run` (push/pr/ci
  skipped). The run's **outcome** decides: `passed` or `checks-passed` is a
  pass even while the CI monitor is still running, and counts only when the
  review, test, document and lint steps all completed. Anything else —
  no-mistakes missing, repo not initialized, no `repo_path`, failed, still
  running, error — is refused; there is no self-reported fallback.
- Before starting a run the gate reads `no-mistakes axi status`: an existing
  run for the current HEAD is attached (a full pass reused, a running one
  reported as in progress), never duplicated. `in_progress: true` means wait
  and re-verify later; do not start another.
- A qa pass is bound to the commit it validated: commit again and the next
  `pipeline_transition` reopens qa for re-verification. The pass also records
  a digest of the working tree (`git status --porcelain` + `git diff HEAD`),
  so uncommitted edits made after the pass are refused the same way.
- qa cannot be skipped: `skip_phases` must not include `qa` and
  `pipeline_transition` cannot jump over a phase that is neither verified
  (done) nor skipped.
  `pipeline_recover` with `strategy: skip` at qa invokes the gate — a pass
  marks the phase **done** (not skipped), anything else is refused (retry or
  escalate).
- Hard-gate evidence (`no-mistakes-hard-gate`) is read-only;
  `pipeline_record_evidence` cannot overwrite it.

## Run tracking

Subagent lifecycle hooks (`subagent_start` / `subagent_stop`, plus a
`pre_llm_call` fallback that closes async/background runs when their
completion marker re-enters the turn) write every delegation to a durable
SQLite DB at `<hermes_home>/mpm_runs.db`. A `post_api_request` hook fires once
per LLM response (main agent + every subagent) and records that turn's
assistant tool-call count to the `turn_batches` table — the parallelism signal
(see [Parallelism telemetry](#parallelism-telemetry)) — folding it into the
matching subagent run's `max_batch_size` / `turn_count` columns. Schema creation happens at plugin
load (in every process, so the CLI and dashboard see the current schema). The
mutating restart-orphan sweep (`running` rows left by a dead process are marked
`crashed`) and retention purge are **deferred** to a lazy once-per-process pass
fired from the **first gateway hook** — not at plugin load, because `register()`
runs before the gateway sets `_HERMES_GATEWAY=1`, so a load-time guard would
always miss and the sweep would never fire. Run by hook, the env is set by then;
the pass is gated on `_HERMES_GATEWAY=1` at runtime and latched to run exactly
once, so the gateway sweeps once and the CLI and dashboard (which never set the
env) never sweep — preserving the cross-process fix that keeps them from
corrupting live runs.

Inspect runs with the no-LLM CLI:

```bash
hermes mpm runs                       # newest 50
hermes mpm runs --status crashed      # filter by status (running|done|failed|crashed|timed_out)
hermes mpm runs --session <id>        # filter by parent session
hermes mpm runs --since 24h           # relative window: <int><s|m|h|d>
hermes mpm runs --limit 200           # 1-1000, newest first (default 50)
```

It prints a fixed-width table (short run id, status, profile/role, age,
duration, BATCH, goal), where BATCH is the run's largest single-turn tool-call
count (`max_batch_size`; `-` when the run never emitted a tool call) — `>1`
means the run batched calls in parallel internally. An unparseable `--since` or
a `--limit` below 1 is rejected with a stderr error and exit code 2, rather than
silently dumping an over-broad list.

Retention defaults to 30 days; override it with `hermes_mpm.runs.retention_days`
(see the configuration table). It purges both ended runs and old `turn_batches`
rows past the cutoff. A non-positive value disables purging.

### Parallelism telemetry

`hermes mpm parallelism` answers "is parallelism working?" — the batch rate,
the fraction of tool-emitting turns that batched more than one tool call,
overall and per model. It reads the durable per-turn tool-call counts
(`turn_batches`, written by the `post_api_request` hook) with no LLM:

```bash
hermes mpm parallelism                 # overall + per-model batch rate
hermes mpm parallelism --since 24h     # relative window: <int><s|m|h|d>
hermes mpm parallelism --model <id>    # restrict to a single model id
```

It prints the overall rate (`multi/tool-turns batched >1`) followed by a
per-model breakdown. With no tool-call turns recorded yet it prints a notice and
exits 0; an unparseable `--since` is rejected (stderr, exit 2) and a DB read
failure is reported (exit 1) rather than crashing.

### Dashboard panel

The same run history is also viewable in the Hermes dashboard. The plugin ships
a self-contained dashboard panel under `dashboard/` (declared in
`dashboard/manifest.json` as the **MPM Runs** tab, mounted after the kanban
tab): a prebuilt frontend bundle (`dashboard/dist/`) plus a backend
`dashboard/plugin_api.py` the host mounts at `/api/plugins/mpm-runs/`, exposing

```
GET /api/plugins/mpm-runs/runs        # filtered, newest-first (status|session|since|limit), plus server clock
GET /api/plugins/mpm-runs/runs/stats  # status -> count aggregate (+ total)
```

The panel backend is deliberately **read-only and maintenance-free**: it owns a
write-incapable (`query_only=ON`) reader connection, never runs the WAL/schema or
restart-orphan sweep, and never creates `mpm_runs.db` — if the gateway hasn't
created the DB yet, both routes degrade to empty results rather than touching it.
This preserves the cross-process rule that only the gateway mutates run state.

## Layout

```
src/hermes_mpm/
  __init__.py          register(ctx) hub, hooks and the delegate_task injector
  stock.py             asks the host which delegation options exist
  plugin.yaml          manifest (entry_point: register)
  profiles.py          loads data/profiles.default.yaml
  routing.py           classify() (used by the routing dry run)
  orchestrator.py      hermes_mpm_orchestrate (parallel fan-out)
  intent.py            the four slash commands
  lore_gate.py         pre_llm_call Lore grounding hook (kb-search + kb-get)
  gate/                fail-closed delegate_task review gate
    __init__.py        register_gate() seam wiring + cross-lab guard
    config.py          ReviewGateConfig / load_gate_config
    adapter.py         hook + middleware callbacks, shared evaluate()
    tiering.py         blast-radius tiers (trivial/standard/elevated/merge_adjacent)
    verdict.py         fail-closed ALLOW/TIGHTEN/BLOCK parsing
    tighten.py         append-only constraint application + tighten-only validation
    reviewer.py        reviewer HTTP call
    audit.py           redacting JSONL audit store
  pipeline.py          pipeline_* tools — 6-phase gate, no-mistakes hard gate at qa for code
  hard_gate.py         no-mistakes executor gate (axi status attach + axi run, fail-closed)
  weather_core.py      deterministic Open-Meteo core (vendored)
  cluster_ops_client.py bounded cluster-ops MCP client (vendored)
  runs_db.py           durable SQLite run-tracking + batch telemetry (init/record/sweep/query/purge)
  cli.py               `hermes mpm` (list-profiles + routing dry-run + gate-status + runs + parallelism)
  dashboard/           "MPM Runs" dashboard panel
    manifest.json      panel manifest (tab, icon, entry/css/api wiring)
    plugin_api.py      read-only FastAPI router (/api/plugins/mpm-runs/)
    dist/              prebuilt frontend bundle (index.js + style.css)
  skills/pm_orchestrator/SKILL.md
  data/profiles.default.yaml
  tests/               test_loads / test_routing / test_orchestrator / test_intent
                       / test_gate / test_runs_db / test_runs_cli / test_runs_hooks
                       / test_turn_batches / test_parallelism_cli
                       / test_dashboard_plugin_api / test_leaf_batch_hint
                       / test_axi_cheatsheet / test_contract_stock
                       / test_contract_gate_cross_lab / test_contract_gate_tighten
                       / test_pipeline_recover / test_hard_gate
tests/
  test_lore_gate.py    parsers, subprocess wrappers and the grounding handler
  test_weather_core.py
```

## Tests

`pytest` runs the unit tests anywhere. `test_contract_stock.py` runs the plugin
against an installed hermes-agent with only the model calls faked; it is skipped
unless hermes-agent v1.1+ is importable and `advanced-delegation` is found
(`$HERMES_HOME/plugins/`, or `HERMES_ADVANCED_DELEGATION_DIR`).

> Note: `system_prompt_file` paths in the shipped profiles point at
> `/opt/hermes/home/profiles/*.md`; making them portable is a later item.
