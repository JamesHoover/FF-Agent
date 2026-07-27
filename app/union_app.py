"""Union app definition for the Streamlit advisor.

Named `union_app.py`, not `app.py`, deliberately. Flyte derives a module name
for the app resolver from this file's path relative to the serve root; as
`app/app.py` that becomes `"app"`, which imports the `app/` *directory* — a
namespace package containing no AppEnvironment. The resolver then silently
skips its arguments, and the container starts with no idea which app to serve
and crash-loops. Any name other than the package's own removes the ambiguity.

Deploy::

    flyte --project ff-agent --domain development serve app/union_app.py

Serve locally against the same definition (no deploy)::

    flyte serve app/union_app.py --local

The app scales to zero: it costs nothing while idle and takes roughly 30 seconds
to wake on the first request. For a tool you check a few times a week, that is
the right trade — set `replicas=(1, 1)` below if you would rather it stay warm.
"""

from __future__ import annotations

from datetime import timedelta

import flyte
import flyte.app

from ff_agent.config import REPO_ROOT
from ff_agent.pipelines.environments import ALL_SECRETS, APP_IMAGE

PORT = 8080

#: How long the app sits idle before scaling to zero.
#:
#: Cold start is roughly 30s, and usage here is bursty — open it Sunday morning,
#: run three tools over ten minutes, close the tab. Too short and you eat a cold
#: start between tool runs; too long and an abandoned tab holds a replica all
#: afternoon. Fifteen minutes covers a realistic session with margin.
SCALEDOWN_AFTER = timedelta(minutes=15)

#: Files to ship into the app container.
#:
#: `include` entries are resolved relative to the *declaring file's* directory —
#: this file lives in `app/`, so a bare "config/**" would look for
#: `app/config/**` and fail. Anchoring on REPO_ROOT makes that independent of
#: where this module sits.
INCLUDE = (
    str(REPO_ROOT / "config"),
    str(REPO_ROOT / "ff_agent"),
    str(REPO_ROOT / "app"),
)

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
    scaling=flyte.app.Scaling(
        replicas=(0, 1),
        # Idle for this long → scale to zero. Long enough that a browsing session
        # doesn't hit a cold start mid-use; short enough that leaving the tab open
        # doesn't hold a replica all afternoon.
        scaledown_after=SCALEDOWN_AFTER,
    ),
    # Union's auth sits in front of the app. Leave this on — the app exposes
    # your league data and can spend Anthropic credits.
    requires_auth=True,
    # Ship the config and the app source into the image.
    include=INCLUDE,
    env_vars={
        # FF_LEAGUE_CONFIG is deliberately unset: ff_agent.config defaults to
        # REPO_ROOT/config/league.yaml, resolved from the package's own location,
        # which is correct wherever the bundle lands. A relative path here would
        # depend on the container's working directory.
        "FF_CACHE_DIR": "/tmp/ff-cache",
        # Streamlit's usage stats are noise in a container.
        "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
        # Start on synthetic data. Yahoo gates its Fantasy API behind a separate
        # approval, so the credentials in the secret store authenticate but are
        # refused. Remove this line (and redeploy) once that approval lands; the
        # app falls back to demo on its own if Yahoo fails, but starting here
        # deliberately avoids an error banner on every page load.
        "FF_DEMO": "1",
    },
)


@app_env.server
async def serve() -> None:
    """Start Streamlit.

    Run as a subprocess rather than through Streamlit's Python API, which is not
    a supported embedding surface.
    """
    import asyncio
    import logging
    import sys
    from pathlib import Path

    log = logging.getLogger("ff-advisor")
    logging.basicConfig(level=logging.INFO, stream=sys.stdout)

    # Absolute, derived from this file. A relative "app/streamlit_app.py" depends
    # on the container's working directory being the bundle root; when it is not,
    # streamlit exits 1 immediately and the pod crash-loops with nothing useful
    # in the logs.
    script = Path(__file__).resolve().parent / "streamlit_app.py"

    log.info("cwd=%s", Path.cwd())
    log.info("script=%s exists=%s", script, script.exists())
    if not script.exists():
        # Make the failure legible instead of a bare exit code.
        listing = (
            sorted(p.name for p in script.parent.iterdir())
            if script.parent.exists()
            else "<no such directory>"
        )
        log.error("Streamlit entrypoint missing. Contents of %s: %s", script.parent, listing)
        raise FileNotFoundError(script)

    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(script),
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
    returncode = await process.wait()
    log.error("streamlit exited with code %s", returncode)
    if returncode != 0:
        raise RuntimeError(f"streamlit exited with code {returncode}")


if __name__ == "__main__":
    flyte.init_from_config()
    handle = flyte.serve(app_env)
    print(f"App URL: {handle.url}")
