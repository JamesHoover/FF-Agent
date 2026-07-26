"""Union app definition for the Streamlit advisor.

Deploy::

    flyte --project ff-agent --domain development serve app/app.py

Serve locally against the same definition (no deploy)::

    flyte serve app/app.py --local

The app scales to zero: it costs nothing while idle and takes roughly 30 seconds
to wake on the first request. For a tool you check a few times a week, that is
the right trade — set `replicas=(1, 1)` below if you would rather it stay warm.
"""

from __future__ import annotations

import flyte
import flyte.app

from ff_agent.pipelines.environments import ALL_SECRETS, APP_IMAGE

PORT = 8080

app_env = flyte.app.AppEnvironment(
    name="ff-advisor",
    description="Advisory-only fantasy football agent for a Yahoo league",
    image=APP_IMAGE,
    # Same secrets as the tasks, same env var names — so nothing in ff_agent
    # needs to know whether it is running in a task or in the app.
    secrets=ALL_SECRETS,
    resources=flyte.Resources(cpu="1", memory="2Gi"),
    port=PORT,
    # Scale to zero when idle; one replica is plenty for a single manager.
    scaling=flyte.app.Scaling(replicas=(0, 1)),
    # Union's auth sits in front of the app. Leave this on — the app exposes
    # your league data and can spend Anthropic credits.
    requires_auth=True,
    # Ship the config and the app source into the image.
    include=("config/**", "app/**", "ff_agent/**"),
    env_vars={
        "FF_LEAGUE_CONFIG": "config/league.yaml",
        "FF_CACHE_DIR": "/tmp/ff-cache",
        # Streamlit's usage stats are noise in a container.
        "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
    },
)


@app_env.server
async def serve() -> None:
    """Start Streamlit.

    Run as a subprocess rather than through Streamlit's Python API, which is not
    a supported embedding surface.
    """
    import asyncio

    process = await asyncio.create_subprocess_exec(
        "streamlit",
        "run",
        "app/streamlit_app.py",
        "--server.port",
        str(PORT),
        "--server.address",
        "0.0.0.0",
        "--server.headless",
        "true",
        # Union terminates TLS and handles auth in front of us; Streamlit's own
        # XSRF/CORS handling conflicts with that proxy.
        "--server.enableCORS",
        "false",
        "--server.enableXsrfProtection",
        "false",
    )
    await process.wait()


if __name__ == "__main__":
    flyte.init_from_config()
    handle = flyte.serve(app_env)
    print(f"App URL: {handle.url}")
