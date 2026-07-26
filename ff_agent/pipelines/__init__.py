"""Flyte 2 / Union orchestration.

* `environments.py` — images, resources, and secret wiring. One place.
* `tasks.py`        — the tasks, and the triggers attached to them.
* `reports.py`      — persisting report output so the app can read it.

Deploy with::

    flyte --project ff-agent --domain development deploy ff_agent/pipelines/tasks.py

Run one manually::

    flyte --project ff-agent --domain development run \\
        ff_agent/pipelines/tasks.py weekly_report
"""
