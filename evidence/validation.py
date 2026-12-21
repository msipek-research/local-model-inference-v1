from collections.abc import Iterator
from dataclasses import dataclass

import networkx as nx


_BINARY_POLARITY = {"true": "yes", "false": "no"}


def _guard_polarity(guard: str) -> str:
    normalized = " ".join(guard.casefold().split())
    return _BINARY_POLARITY.get(normalized, normalized)


@dataclass(frozen=True)
class ValidationFinding:
    rule: str
    path: str
    message: str
    subjects: tuple[str, ...] = ()


def _records(payload: object, key: str) -> Iterator[tuple[int, dict]]:
    records = payload.get(key) if isinstance(payload, dict) else None
    if isinstance(records, list):
        for index, record in enumerate(records):
            if isinstance(record, dict):
                yield index, record


def validate_nodes(nodes: object, description: str) -> Iterator[ValidationFinding]:
    """Check the structural markers before inferring their connections."""
    starts, ends = [], []
    forks, joins = [], []
    for index, node in _records(nodes, "nodes"):
        kind = node.get("type")
        if kind == "start":
            starts.append(node.get("id"))
        elif kind == "end":
            ends.append(node.get("id"))
        elif kind == "fork":
            forks.append(node.get("id"))
        elif kind == "join":
            joins.append(node.get("id"))
    if len(forks) != len(joins):
        yield ValidationFinding(
            "parallel_pairs", "nodes",
            f"Found forks {forks!r} and joins {joins!r}. Which operations run concurrently? "
            "Include each concurrent operation and one fork and join per parallel block. "
            "Remove unsupported markers for alternatives or sequential work.",
        )
    if (starts or ends) and (len(starts) != 1 or not ends):
        yield ValidationFinding(
            "node_boundaries", "nodes",
            f"Include exactly one start and at least one end. Found start IDs {starts!r} and end IDs {ends!r}.",
        )


def validate_edges(edges: object, nodes: object, description: str) -> Iterator[ValidationFinding]:
    """Report per-edge findings first, then inspect the assembled control flow."""
    node_records = {
        node["id"]: (index, node) for index, node in _records(nodes, "nodes")
        if isinstance(node.get("id"), str)
    }
    valid_ids = ", ".join(sorted(node_records)) or "(none)"
    starts = [node_id for node_id, (_, node) in node_records.items() if node.get("type") == "start"]
    ends = [node_id for node_id, (_, node) in node_records.items() if node.get("type") == "end"]
    seen_guards: dict[tuple[str, str], tuple[object, str]] = {}
    outgoing_targets: dict[str, set[str]] = {
        node_id: set() for node_id, (_, node) in node_records.items()
        if node.get("type") in ("action", "decision")
    }
    for sentence_index, sentence in _records(edges, "sentences"):
        for edge_index, edge in _records(sentence, "edges"):
            path = f"sentences[{sentence_index}].edges[{edge_index}]"
            source, target, guard = edge.get("source"), edge.get("target"), edge.get("guard")
            context = f"Edge {source!r} -> {target!r} (sentence {sentence.get('id')!r})"
            yield from _edge_findings(
                edge, path, context, description, node_records, valid_ids, bool(starts or ends),
            )
            if not isinstance(source, str) or not isinstance(target, str):
                continue
            if source in outgoing_targets and target in node_records:
                outgoing_targets[source].add(target)
            previous_guard, previous_path = seen_guards.setdefault((source, target), (guard, path))
            if guard != previous_guard:
                yield ValidationFinding(
                    "conflicting_guards", f"{path}.guard",
                    f"{context}: guard {guard!r} conflicts with {previous_guard!r} at "
                    f"{previous_path}.guard. Use one guard per directed pair. For an optional "
                    "action, send the skip outcome to the next shared action.",
                )

    yield from _successor_findings(node_records, outgoing_targets, seen_guards)

    graph = nx.DiGraph()
    graph.add_nodes_from(node_records)
    graph.add_edges_from(
        (source, target) for source, target in seen_guards
        if source in node_records and target in node_records
    )
    yield from _parallel_findings(node_records, graph)
    if len(starts) == 1 and ends:
        yield from _boundary_findings(graph, seen_guards, starts[0], ends)


def _parallel_findings(node_records: dict, graph: nx.DiGraph) -> Iterator[ValidationFinding]:
    for node_id, (index, node) in node_records.items():
        kind = node.get("type")
        if kind not in ("fork", "join"):
            continue
        if graph.degree(node_id) == 0:
            yield ValidationFinding(
                "isolated_parallel_node", f"nodes[{index}]",
                f"The {kind} {node_id!r} has no transitions. Verify concurrent execution against the source. "
                "If supported, connect it to its parallel branches.",
                (node_id,),
            )
        elif kind == "fork" and graph.out_degree(node_id) < 2:
            yield ValidationFinding(
                "fork_successors", f"nodes[{index}]",
                f"Fork {node_id!r} needs at least two distinct successors. Which steps begin each branch?",
            )
        elif kind == "join" and (graph.in_degree(node_id) < 2 or graph.out_degree(node_id) != 1):
            yield ValidationFinding(
                "join_degree", f"nodes[{index}]",
                f"Join {node_id!r} needs at least two incoming branches and one continuation. "
                f"Found {graph.in_degree(node_id)} incoming and {graph.out_degree(node_id)} outgoing.",
            )


def _edge_findings(
    edge: dict,
    path: str,
    context: str,
    description: str,
    node_records: dict[str, tuple[int, dict]],
    valid_ids: str,
    has_boundaries: bool,
) -> Iterator[ValidationFinding]:
    source, target, guard = edge.get("source"), edge.get("target"), edge.get("guard")
    for field, endpoint in (("source", source), ("target", target)):
        if isinstance(endpoint, str) and endpoint in node_records:
            continue
        message = (
            f"{context}: {field} {endpoint!r} is not an extracted node ID. "
            f"Valid IDs: {valid_ids}."
        )
        if endpoint is None and has_boundaries:
            message += " Use the extracted boundary node ID for a start or end transition."
        elif endpoint is None:
            message += " If this edge only marks the start or end, remove the edge."
        yield ValidationFinding("edge_endpoint", f"{path}.{field}", message)

    if not isinstance(source, str) or source not in node_records:
        return
    source_type = node_records[source][1].get("type")
    if source_type == "decision":
        if not isinstance(guard, str) or not guard.strip():
            yield ValidationFinding("decision_guard", f"{path}.guard", f"{context}: provide a nonblank decision guard.")
    elif guard is not None:
        yield ValidationFinding(
            "guard_source", f"{path}.guard",
            f"{context}: guard {guard!r} leaves a node of type {source_type!r}. "
            "Guards belong on edges leaving a decision. Recheck the source and transition, "
            "or use null for a valid unguarded edge.",
        )


def _successor_findings(
    node_records: dict[str, tuple[int, dict]],
    outgoing_targets: dict[str, set[str]],
    seen_guards: dict[tuple[str, str], tuple[object, str]],
) -> Iterator[ValidationFinding]:
    for node_id, targets in outgoing_targets.items():
        index, node = node_records[node_id]
        label = node.get("label")
        target_ids = ", ".join(sorted(targets)) or "(none)"
        if node.get("type") == "action" and len(targets) > 1:
            yield ValidationFinding(
                "action_successors", f"nodes[{index}]",
                f"Action {node_id!r} ({label!r}) can have at most one outgoing target. "
                f"Found {len(targets)}: {target_ids}. Keep the immediate next step and route "
                "alternative or parallel branches through their decision or fork node.",
            )
        elif node.get("type") == "decision" and len(targets) < 2:
            yield ValidationFinding(
                "decision_successors", f"nodes[{index}]",
                f"Decision {node_id!r} ({label!r}) needs at least two distinct outgoing targets. "
                f"Found {len(targets)}: {target_ids}. "
                "Use the source text to identify the immediate target of each outcome.",
            )
        elif node.get("type") == "decision":
            outcomes = {}
            for target in sorted(targets):
                guard = seen_guards[node_id, target][0]
                if not isinstance(guard, str) or not guard.strip():
                    continue
                polarity = _guard_polarity(guard)
                if polarity in outcomes:
                    yield ValidationFinding(
                        "duplicate_decision_guards", f"nodes[{index}]",
                        f"Decision {node_id!r} ({label!r}) repeats outcome {guard!r} for "
                        f"{outcomes[polarity]!r} and {target!r}. Check which decision owns each outcome.",
                    )
                else:
                    outcomes[polarity] = target


def _boundary_findings(
    graph: nx.DiGraph,
    seen_guards: dict[tuple[str, str], tuple[object, str]],
    start: str,
    ends: list[str],
) -> Iterator[ValidationFinding]:
    if graph.out_degree(start) != 1:
        yield ValidationFinding(
            "edge_boundaries", "sentences",
            f"Start {start!r} needs exactly one outgoing edge. "
            f"Found targets: {sorted(graph.successors(start))!r}.",
        )
    for (source, target), (_, path) in seen_guards.items():
        if target == start or source in ends:
            reason = "start cannot have incoming edges" if target == start else "end cannot have outgoing edges"
            yield ValidationFinding(
                "edge_boundaries", path,
                f"Remove edge {source!r} -> {target!r}: {reason}.",
            )

    distance = nx.single_source_shortest_path_length(graph, start)
    unreachable = set(graph) - distance.keys()
    can_end = set(ends).union(*(nx.ancestors(graph, end) for end in ends))
    cannot_end = set(graph) - can_end
    end_label = repr(ends[0]) if len(ends) == 1 else repr(ends)
    if unreachable or cannot_end:
        yield ValidationFinding(
            "edge_connectivity", "sentences",
            f"Unreachable from start {start!r}: {sorted(unreachable)!r}. "
            f"Cannot reach end {end_label}: {sorted(cannot_end)!r}. "
            + _connection_questions(graph, distance, unreachable, cannot_end),
            tuple([f"unreachable:{node}" for node in sorted(unreachable)]
                  + [f"cannot_end:{node}" for node in sorted(cannot_end)]),
        )


def _connection_questions(
    graph: nx.DiGraph, distance: dict[str, int], unreachable: set[str], cannot_end: set[str],
) -> str:
    """Ask about the breaks in the flow, including closed loops with no leaf."""
    questions = []
    # Collapse cycles only for diagnosis. A closed loop can have no zero-degree node.
    regions = nx.condensation(graph)
    blocked = []
    entries = []
    for region, members in regions.nodes(data="members"):
        if regions.out_degree(region) == 0 and members <= cannot_end and not members & unreachable:
            blocked.append(sorted(members, key=lambda node: (distance[node], node)))
        if regions.in_degree(region) == 0 and members <= unreachable:
            entries.append(sorted(members))
    for group in sorted(blocked, key=lambda items: (distance[items[0]], items[0])):
        node = group[0]
        if len(group) == 1 and not graph.has_edge(node, node):
            questions.append(f"Reachable path stops at {node!r}. What follows it immediately?")
        else:
            questions.append(f"Reachable loop {group!r} has no exit. Which outcome leaves it and where?")
    for group in sorted(entries):
        questions.append(f"What should lead into {group!r} from the process?")
    return " ".join(questions)
