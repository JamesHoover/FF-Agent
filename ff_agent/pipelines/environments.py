"""Task environments: images, resources, secrets.

Everything infrastructural lives here so a task file contains only logic. Two
images because the dependency profiles genuinely differ:

* `ANALYSIS_IMAGE` — adds nflreadpy (polars + pyarrow). Big, needed by the
  sync task only.
* `APP_IMAGE` — adds streamlit. What the interactive app runs on.

## Secrets

Union secrets are created once from the CLI and mounted as environment variables
with the same names the code reads locally from `.env` — so `ff_agent.config`
has exactly one code path::

    flyte create secret ff-yahoo-client-id      --value "..."
    flyte create secret ff-yahoo-client-secret  --value "..."
    flyte create secret ff-yahoo-refresh-token  --value "..."
    flyte create secret ff-anthropic-api-key    --value "..."
    flyte create secret ff-odds-api-key         --value "..."   # optional

Omit `--value` to be prompted instead, which keeps the secret out of your shell
history — worth doing for the refresh token.
"""

from __future__ import annotations

import flyte

# ---------------------------------------------------------------------------
# Secrets
# ---------------------------------------------------------------------------
# A secret listed here must exist in the project or deployment fails, so this
# list is deliberately the *minimum* needed to run. Optional providers are
# commented out rather than declared-and-empty: an unused credential should not
# be a deployment prerequisite.
#
# Create these once per project:
#
#   flyte create secret ff-yahoo-client-id     --value "..."
#   flyte create secret ff-yahoo-client-secret          # prompts; stays out of shell history
#   flyte create secret ff-yahoo-refresh-token          # prompts
#
#: Yahoo. Required — without it there is no league data.
CORE_SECRETS = [
    flyte.Secret(key="ff-yahoo-client-id", as_env_var="YAHOO_CLIENT_ID"),
    flyte.Secret(key="ff-yahoo-client-secret", as_env_var="YAHOO_CLIENT_SECRET"),
    flyte.Secret(key="ff-yahoo-refresh-token", as_env_var="YAHOO_REFRESH_TOKEN"),
]

#: Optional providers, each disabled until you have the credential.
#:
#: To enable the written explanations and chat:
#:   1. flyte create secret ff-anthropic-api-key   # prompts for the value
#:   2. uncomment the Secret below
#:   3. redeploy
#:
#: Same pattern for The Odds API (`ff-odds-api-key` -> ODDS_API_KEY), which adds
#: Vegas totals for game-script reasoning.
#:
#: `ff_agent.config` treats a blank value as unset, so a secret created empty is
#: equivalent to one that does not exist — the provider simply stays off.
OPTIONAL_SECRETS: list[flyte.Secret] = [
    # flyte.Secret(key="ff-anthropic-api-key", as_env_var="ANTHROPIC_API_KEY"),
    # flyte.Secret(key="ff-odds-api-key", as_env_var="ODDS_API_KEY"),
]

ALL_SECRETS = [*CORE_SECRETS, *OPTIONAL_SECRETS]


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
def _base_image() -> flyte.Image:
    """Project dependencies from pyproject.toml, built by Union."""
    return flyte.Image.from_debian_base(python_version=(3, 12)).with_uv_project(
        "pyproject.toml"
    )


#: Analysis + sync. Includes the heavy nflverse extra (polars + pyarrow).
ANALYSIS_IMAGE = _base_image().with_pip_packages("nflreadpy>=0.1.5")

#: The Streamlit app.
#: Keep in step with the `app` extra in pyproject.toml — >=1.60 for the `width`
#: parameter that replaced `use_container_width`.
APP_IMAGE = _base_image().with_pip_packages("streamlit>=1.60")


# ---------------------------------------------------------------------------
# Environments
# ---------------------------------------------------------------------------
#: Data sync. Network-bound rather than CPU-bound, but nflverse parquet parsing
#: wants real memory.
sync_env = flyte.TaskEnvironment(
    name="ff-sync",
    image=ANALYSIS_IMAGE,
    secrets=ALL_SECRETS,
    resources=flyte.Resources(cpu="1", memory="4Gi"),
    env_vars={
        # Keep provider caches on the task's writable layer.
        "FF_CACHE_DIR": "/tmp/ff-cache",
        "FF_LOG_LEVEL": "INFO",
    },
    # Re-syncing the same week within the hour returns the cached snapshot, which
    # makes iterating on downstream analysis cheap. `overwrite_cache=True` on a
    # run forces a fresh pull.
    cache=flyte.Cache(behavior="auto", version_override="v1"),
)

#: Analysis and report generation. Lighter, and never cached — a report should
#: reflect the moment it ran.
analysis_env = flyte.TaskEnvironment(
    name="ff-analysis",
    image=ANALYSIS_IMAGE,
    secrets=ALL_SECRETS,
    resources=flyte.Resources(cpu="1", memory="2Gi"),
    env_vars={"FF_CACHE_DIR": "/tmp/ff-cache", "FF_LOG_LEVEL": "INFO"},
    cache="disable",
)
