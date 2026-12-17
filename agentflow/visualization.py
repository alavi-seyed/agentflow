"""Workflow graph visualization for AgentFlow (.awf).

Renders the validated dependency DAG as a Mermaid flowchart, so that the graph
can be pasted into mermaid.live, a Markdown file, or any GitHub README (which
renders Mermaid natively).

The renderer is deliberately pure: it takes the already-validated semantic
model and produces text. It never mutates the model and never executes the
program.
"""

from __future__ import annotations

from agentflow.semantics import SemanticModel

_INDENT = "    "


def _task_label(model: SemanticModel, name: str) -> str:
    """Build a human label for one task, including its retry/simulate flags."""
    task = model.tasks[name]
    marks: list[str] = []
    if task.has_retry:
        marks.append("RETRY")
    if task.has_simulate:
        marks.append("SIMULATE")
    suffix = f" [{', '.join(marks)}]" if marks else ""
    return f"{name}{suffix}"


def render_mermaid(model: SemanticModel, *, title: str | None = None) -> str:
    """Render the workflow DAG as Mermaid ``flowchart TD`` source text."""
    lines: list[str] = []
    if title:
        lines.append("---")
        lines.append(f"title: {title}")
        lines.append("---")

    lines.append("flowchart TD")

    agent_node: dict[str, str] = {}
    for index, agent_name in enumerate(model.agents, start=1):
        node_id = f"ag{index}"
        agent_node[agent_name] = node_id
        agent_symbol = model.agents[agent_name]
        role = f" - {agent_symbol.role}" if agent_symbol.role else ""
        lines.append(f'{_INDENT}{node_id}(["{agent_name}{role}"])')

    task_node: dict[str, str] = {}
    for index, task_name in enumerate(model.tasks, start=1):
        node_id = f"tk{index}"
        task_node[task_name] = node_id
        lines.append(f'{_INDENT}{node_id}["{_task_label(model, task_name)}"]')

    for task_name, task_symbol in model.tasks.items():
        agent_id = agent_node.get(task_symbol.agent_name)
        if agent_id is not None:
            lines.append(f"{_INDENT}{agent_id} -. runs .-> {task_node[task_name]}")

    for edge in model.dependency_edges:
        source = task_node.get(edge.prerequisite)
        target = task_node.get(edge.dependent)
        if source is not None and target is not None:
            lines.append(f"{_INDENT}{source} --> {target}")

    lines.append(f"{_INDENT}classDef agent fill:#efedf7,stroke:#241a4d,stroke-width:1px")
    lines.append(f"{_INDENT}classDef task fill:#ffffff,stroke:#3b2a7a,stroke-width:1px")

    agent_ids = ",".join(agent_node.values())
    task_ids = ",".join(task_node.values())
    if agent_ids:
        lines.append(f"{_INDENT}class {agent_ids} agent")
    if task_ids:
        lines.append(f"{_INDENT}class {task_ids} task")

    return "\n".join(lines)


def render_dot(model: SemanticModel) -> str:
    """Render the same DAG as Graphviz DOT, for tools that prefer Graphviz."""
    lines = ["digraph AgentFlow {", f'{_INDENT}rankdir=TD;', f'{_INDENT}node [shape=box];']

    for agent_name in model.agents:
        agent_symbol = model.agents[agent_name]
        role = f" - {agent_symbol.role}" if agent_symbol.role else ""
        lines.append(f'{_INDENT}"agent:{agent_name}" [shape=ellipse, label="{agent_name}{role}"];')

    for task_name in model.tasks:
        lines.append(f'{_INDENT}"task:{task_name}" [label="{_task_label(model, task_name)}"];')

    for task_name, task_symbol in model.tasks.items():
        if task_symbol.agent_name in model.agents:
            lines.append(
                f'{_INDENT}"agent:{task_symbol.agent_name}" -> "task:{task_name}" [style=dashed, label="runs"];'
            )

    for edge in model.dependency_edges:
        lines.append(f'{_INDENT}"task:{edge.prerequisite}" -> "task:{edge.dependent}";')

    lines.append("}")
    return "\n".join(lines)
