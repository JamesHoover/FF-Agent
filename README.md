# FF-Agent

An advisory-only fantasy football agent for a Yahoo league, built on
[Flyte 2](https://www.union.ai/docs/v2/flyte/) and deployed on Union.

It reads your league, computes recommendations with deterministic Python, and
uses Claude to explain them. **It never touches your team** — no lineup
submissions, no adds or drops, no waiver claims, no trade responses. Every
decision stays with you. That guarantee is enforced in code
([`ff_agent/safety.py`](ff_agent/safety.py)), not by convention.

## What it does

| Tool | Answers |
|---|---|
| `recommend_lineup` | Who to start and sit, with per-player reasoning and confidence |
| `analyze_opponent` | Their likely lineup, and whether you should take on more or less variance |
| `recommend_waivers` | Best available players by **marginal** lineup value, with FAAB bids |
| `compare_players` | Any two players across this week / rest of season / playoffs / trade value |
| `explore_trades` | Mutually beneficial 1-for-1 ideas (scaffolded — see below) |
| `season_outlook` | Standings, playoff position, thin positions, bye-week crunches |
| `league_snapshot` | Raw current state of every roster |

Plus a chat interface where Claude picks and runs these tools itself.

## Architecture

```
Yahoo Fantasy API ─┐
nflverse           ├─→ LeagueState ─→ analysis/ ─→ tools/ ─┬─→ Streamlit app
Sleeper            │   (one snapshot)  (pure math)         ├─→ scheduled reports
The Odds API       │                                       └─→ Claude chat
open-meteo        ─┘
```

Three properties this layout is designed to protect:

**Python computes, Claude explains.** Projections, optimal lineups, marginal
waiver value, and win probability are deterministic and tested. Claude receives
those numbers and writes the reasoning — it never does the arithmetic. An LLM
doing math over fifteen players is how you get confidently wrong advice.

**Tools receive state, they don't fetch it.** Every tool is a pure function of
`(LeagueState, params) -> ToolResult`. That is why the whole test suite runs with
no credentials and no network, and why adding a tool mid-season is cheap.

**Providers degrade, they don't fail.** Any data source can be switched off in
config or die at runtime; you lose that dimension of analysis and get a warning,
not a broken Sunday morning.

External player identity is resolved through nflverse's `load_ff_playerids()`
crosswalk, which carries Yahoo, GSIS, and Sleeper ids for the same player — so
metrics join on **Yahoo's own player id**, not on a normalized name. Name
matching stays as a fallback for players missing from the crosswalk (rookies,
recent signings) and for snap counts, which publish only a name.

### Layout

```
ff_agent/
├── config.py            Settings + secrets. Env vars locally and on Union.
├── models.py            Domain models — everything crossing a boundary
├── safety.py            The read-only guarantee
├── data/
│   ├── identity.py      Cross-source player name matching
│   ├── yahoo/           Auth, read-only client, JSON parsing, LeagueState assembly
│   └── providers/       nflverse, Sleeper, odds, weather behind one protocol
├── analysis/            Deterministic: scoring, projections, optimizer, strategy
├── tools/               The registry + one file per tool
├── llm/                 Claude client and prompts
└── pipelines/           Flyte environments, tasks, triggers
app/                     Streamlit UI + Union AppEnvironment
```

## Setup

### 1. Install

```bash
uv venv --python 3.12
uv pip install -e ".[dev,app,nflverse]"
```

### 2. Yahoo credentials

Register an app at <https://developer.yahoo.com/apps/>:

- **Application Type:** Web Application
- **Redirect URI:** `https://localhost:8080`
- **API Permissions:** Fantasy Sports → **Read**

Then run the one-time OAuth flow:

```bash
cp .env.example .env
python scripts/yahoo_auth.py
```

It prints your `YAHOO_REFRESH_TOKEN`. Put it in `.env`.

> **`.env` is gitignored.** This repo is public — no credential ever belongs in a
> committed file. The `.gitignore` blocks `.env`, `secrets/`, `*.key`, and token
> caches. `config/league.yaml` is committed and contains no secrets.

### 3. Anthropic API key

From <https://platform.claude.com/> → API keys, into `.env` as
`ANTHROPIC_API_KEY`. The deterministic analysis works without it; you lose the
written explanations and chat.

### 4. Configure your league

```bash
python -m ff_agent.cli sync-league    # prints what Yahoo reports
```

Copy your `league_id` and `my_team_key` from its output into
`config/league.yaml`, and confirm the scoring and roster slots match. Then:

```bash
python -m ff_agent.cli doctor         # verifies config + credentials
python -m ff_agent.cli run recommend_lineup
```

## Deploying to Union

### Create the secrets

```bash
flyte create secret ff-yahoo-client-id     --value "..."
flyte create secret ff-yahoo-client-secret            # prompts; stays out of shell history
flyte create secret ff-yahoo-refresh-token            # prompts
flyte create secret ff-anthropic-api-key              # prompts
flyte create secret ff-odds-api-key        --value "" # optional
```

The env var names these mount as are identical to the ones in `.env`, so
`ff_agent.config` has exactly one code path either way.

### Deploy the tasks and schedules

```bash
flyte --project ff-agent --domain development deploy ff_agent/pipelines/tasks.py
```

### Deploy the app

```bash
flyte --project ff-agent --domain development serve app/union_app.py
```

The app scales to zero — free while idle, ~30s cold start. Set
`Scaling(replicas=(1, 1))` in `app/union_app.py` to keep it warm.

## Schedule

Four triggers, timed to when fantasy decisions actually get made:

| Trigger | When (ET) | Why then |
|---|---|---|
| `nightly_sync` | 5:00am daily | Warm the cache, catch overnight injury news |
| `waiver_report` | 7:00am Tuesday | MNF settled, wire has processed |
| `lineup_check` | 4:00pm Thursday | Before TNF locks those players |
| `final_lineup` | 11:00am Sunday | After inactives, before 1pm kickoffs |

All declared in `America/New_York`, not UTC — a UTC cron drifts an hour when DST
ends in November, which is exactly when the playoffs start.

Change the schedule in
[`ff_agent/pipelines/tasks.py`](ff_agent/pipelines/tasks.py) and redeploy. Which
tools each report runs is the `REPORT_RECIPES` dict in the same file.

## Adding a tool

The extension point, and the thing to keep cheap:

```python
# ff_agent/tools/my_thing.py
from pydantic import BaseModel
from ff_agent.models import LeagueState, ToolResult
from ff_agent.tools.base import tool

class MyParams(BaseModel):
    week: int | None = None

@tool("my_analysis",
      "What it does. Call this when the user asks about X.",
      params=MyParams)
def my_analysis(state: LeagueState, params: MyParams) -> ToolResult:
    return ToolResult(tool="my_analysis", summary="...")
```

Add one import line to `ff_agent/tools/__init__.py`. It now appears in the
Streamlit sidebar (form generated from `MyParams`), in Claude's tool list, in the
CLI, and can be added to any report recipe. No other file changes.

## Testing

```bash
pytest                    # no credentials or network needed
pytest tests/test_safety.py -v    # the read-only guarantee
```

The suite covers the scoring engine (exact point values per format), the lineup
optimizer (including the flex-stranding case that a naive greedy fill gets
wrong), Yahoo's JSON shape, every tool against a fixture league, and the
advisory-only enforcement.

## What is deliberately unfinished

Honest status, because the foundation is built to be extended and knowing where
the seams are matters more than a clean-looking surface:

- **Projections** ([`analysis/projections.py`](ff_agent/analysis/projections.py))
  are a simple blend of season pace, usage, Vegas implied totals, and an injury
  haircut, with floor/ceiling from positional volatility priors. This is the
  highest-leverage thing to improve and the natural next piece of work.
- **Trade analysis** ([`tools/trades.py`](ff_agent/tools/trades.py)) does 1-for-1
  swaps only and does **not** estimate acceptance likelihood. Doing that properly
  needs a manager-preference model built from transaction history — which is
  already being fetched.
- **nflverse red-zone usage** is not wired up — it needs a large play-by-play
  pull that should sit behind a config flag. Target share, air-yards share,
  carries, and snap share all work, joined on Yahoo player id via nflverse's
  `load_ff_playerids()` crosswalk with a name-match fallback.
- **Weather** takes the worst wind in a 7-day window rather than the actual
  kickoff day, pending a schedule join.
- **Draft assistant** from the original spec is not built — the season is
  underway. The tool registry is where it would go.
- **Yahoo parsing is untested against a live account.** The parsers are written
  against Yahoo's documented shape and pinned by
  [`tests/test_yahoo_parse.py`](tests/test_yahoo_parse.py), but the first real
  `sync-league` may surface field-name surprises. That is the first thing to run.

## License

Private project. Not affiliated with Yahoo or the NFL.
