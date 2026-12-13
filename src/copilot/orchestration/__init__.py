"""Prefect orchestration of the Support Copilot ML lifecycle.

DVC stays the build system (what is stale, caching, lineage); Prefect decides *when* the
pipeline runs and *what happens after* it: quality gates, champion promotion, re-scoring
open tickets, drift monitoring, retries, schedules and a run history.
"""
