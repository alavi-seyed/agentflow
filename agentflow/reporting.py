"""Execution trace and workflow summary reporting for AgentFlow (.awf).

The interpreter collects a deterministic ``TraceEvent`` stream; this module turns
that stream into the human-readable output of ``--run`` and ``--run --trace``.
Keeping the formatting here means the interpreter stays focused on execution and
the presentation can change without touching the engine.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agentflow.runtime import ExecutionResult, TraceEvent

__all__ = ["format_summary", "format_trace"]


def format_trace(trace: tuple["TraceEvent", ...]) -> str:
    """Format an ordered execution trace as deterministic human-readable lines."""
    lines: list[str] = ["--- EXECUTION TRACE ---"]
    for event in trace:
        lines.append(f"[{event.seq:03d}] {event.kind}: {event.message}")
    return "\n".join(lines)


def format_summary(result: "ExecutionResult") -> str:
    """Format a concise final execution summary for CLI --run output."""
    succeeded = sum(1 for task in result.tasks.values() if task.status == "SUCCESS")
    failed = sum(1 for task in result.tasks.values() if task.status == "FAILED")
    pending = sum(1 for task in result.tasks.values() if task.status == "PENDING")
    return (
        f"[Workflow Summary] status={result.workflow_status} "
        f"tasks={len(result.tasks)} "
        f"(succeeded={succeeded}, failed={failed}, pending={pending})"
    )
