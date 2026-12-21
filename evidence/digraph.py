import networkx as nx

from .provenance import has_source_evidence


def insert_missing_joins(graph: nx.DiGraph) -> list[str]:
    """Insert joins at unambiguous reconvergence points and describe each edit."""
    roots = [node for node, attrs in graph.nodes(data=True) if attrs.get("type") == "start"]
    if not roots:
        roots = [node for node, degree in graph.in_degree if degree == 0]
    if len(roots) != 1:
        return []

    root = roots[0]
    changes = []
    forks = [node for node in nx.dfs_postorder_nodes(graph, root) if graph.nodes[node].get("type") == "fork"]
    for fork in forks:
        branches = list(graph.successors(fork))
        if len(branches) < 2:
            continue

        exit_node = object()
        with_exit = graph.copy()
        with_exit.add_node(exit_node)
        with_exit.add_edges_from((node, exit_node) for node, degree in graph.out_degree if degree == 0)
        postdominators = nx.immediate_dominators(with_exit.reverse(copy=False), exit_node)
        reconvergence = postdominators.get(fork, exit_node)
        if (
            reconvergence is exit_node or reconvergence == fork
            or graph.nodes[reconvergence].get("type") == "join"
            or any(branch not in postdominators for branch in branches)
        ):
            continue

        before_join = nx.subgraph_view(graph, filter_node=lambda node: node != reconvergence)
        predecessors = set(graph.predecessors(reconvergence))
        branch_regions = [
            {branch} | nx.descendants(before_join, branch) if branch != reconvergence else set()
            for branch in branches
        ]
        ingress = [region & predecessors if region else {fork} for region in branch_regions]
        region_nodes = set().union(*branch_regions)
        without_fork = nx.subgraph_view(graph, filter_node=lambda node: node != fork)
        outside = {root} | nx.descendants(without_fork, root) if root != fork else set()
        if (
            fork in region_nodes or region_nodes & outside or not all(ingress)
            or not region_nodes <= postdominators.keys()
            or len(region_nodes) != sum(map(len, branch_regions))
        ):
            continue

        join = _add_synthetic_node(graph, f"join-{fork}", type="join")
        for source in list(graph.predecessors(reconvergence)):
            if source in region_nodes or source == fork:
                graph.add_edge(source, join, **graph.edges[source, reconvergence])
                graph.remove_edge(source, reconvergence)
        graph.add_edge(join, reconvergence)
        changes.append(f"Inserted join {join!r} for fork {fork!r} before {reconvergence!r}")
    return changes


def _records(payload: object, key: str) -> list[dict]:
    records = payload.get(key) if isinstance(payload, dict) else None
    if not isinstance(records, list) or any(not isinstance(record, dict) for record in records):
        raise ValueError(f"Expected a JSON object containing a {key!r} array of objects")
    return records


def complete_boundary_edges(
    nodes: object, edges: object, *, description: str | None = None
) -> tuple[object, list[str]]:
    """Fix explicit boundaries when the extracted interior flow makes the fix unambiguous."""
    try:
        records = _records(nodes, "nodes")
        sentences = [{**sentence, "edges": list(_records(sentence, "edges"))}
                     for sentence in _records(edges, "sentences")]
    except ValueError:
        return edges, []

    starts = [node.get("id") for node in records if node.get("type") == "start"]
    ends = [node.get("id") for node in records if node.get("type") == "end"]
    if not sentences or len(starts) != 1 or len(ends) != 1:
        return edges, []
    start, end = starts[0], ends[0]
    if not isinstance(start, str) or not isinstance(end, str) or start == end:
        return edges, []

    changes = []
    interior = nx.DiGraph()
    for node in records:
        node_id = node.get("id")
        if isinstance(node_id, str) and node_id not in (start, end):
            interior.add_node(node_id, type=node.get("type"))

    start_connected = end_connected = False
    for sentence in sentences:
        kept = []
        for edge in sentence["edges"]:
            source, target = edge.get("source"), edge.get("target")
            if source == target == end:
                changes.append(f"Removed invalid end self-loop {end!r} -> {end!r}")
                continue
            kept.append(edge)
            start_connected |= source == start
            end_connected |= target == end
            if isinstance(source, str) and isinstance(target, str) and source in interior and target in interior:
                interior.add_edge(source, target)
        sentence["edges"] = kept

    if not interior and all(not sentence["edges"] for sentence in sentences):
        sentences[0]["edges"].append({"source": start, "target": end, "guard": None, "evidence": None})
        changes.append(f"Added start-to-end edge {start!r} -> {end!r} for an empty process")

    entries = [node for node, degree in interior.in_degree if degree == 0]
    terminals = [node for node, degree in interior.out_degree if degree == 0]
    implied_edges = set()
    if len(entries) == 1 and len(nx.descendants(interior, entries[0])) == len(interior) - 1:
        entry = entries[0]
        implied_edges.add((start, entry))
        if not start_connected:
            # Append inferred links after the extracted rows to keep their edge IDs stable.
            sentences[-1]["edges"].append({"source": start, "target": entry, "guard": None, "evidence": None})
            changes.append(f"Added start edge {start!r} -> {entry!r}")
    if len(terminals) == 1:
        terminal = terminals[0]
        if interior.nodes[terminal]["type"] in ("action", "join") and len(nx.ancestors(interior, terminal)) == len(interior) - 1:
            implied_edges.add((terminal, end))
            if not end_connected:
                sentences[-1]["edges"].append({"source": terminal, "target": end, "guard": None, "evidence": None})
                changes.append(f"Added end edge {terminal!r} -> {end!r}")

    if description is not None:
        for sentence in sentences:
            for index, edge in enumerate(sentence["edges"]):
                source, target = edge.get("source"), edge.get("target")
                evidence = edge.get("evidence")
                if (
                    isinstance(source, str) and isinstance(target, str)
                    and (source, target) in implied_edges and edge.get("guard") is None
                    and evidence is not None and not has_source_evidence(evidence, description)
                ):
                    cleaned = {**edge, "evidence": None}
                    if "provenance" in cleaned:
                        cleaned["provenance"] = None
                    sentence["edges"][index] = cleaned
                    changes.append(f"Cleared invalid evidence on implied edge {source!r} -> {target!r}")

    return ({**edges, "sentences": sentences}, changes) if changes else (edges, [])


def extracted_to_digraph(
    nodes: object, edges: object, *, fallback_changes: list[str] | None = None
) -> nx.DiGraph:
    """Build the graph, optionally recording and discarding unusable transitions."""
    def reject(message: str) -> None:
        if fallback_changes is None:
            raise ValueError(message)
        fallback_changes.append(message)

    def records(payload: object, key: str) -> list[dict]:
        if fallback_changes is None:
            return _records(payload, key)
        values = payload.get(key) if isinstance(payload, dict) else None
        if not isinstance(values, list):
            reject(f"Discarded malformed {key} collection")
            return []
        valid = []
        for index, value in enumerate(values):
            if isinstance(value, dict):
                valid.append(value)
            else:
                reject(f"Discarded malformed {key}[{index}] record")
        return valid

    graph = nx.DiGraph()
    for record in records(nodes, "nodes"):
        node, kind, label = record.get("id"), record.get("type"), record.get("label")
        if not isinstance(node, str) or not node or node in graph:
            reject(f"Missing or duplicate extracted node ID: {node!r}")
            continue
        if kind in ("start", "end", "fork", "join") and label is None:
            graph.add_node(node, type=kind)
        elif kind in ("action", "decision") and isinstance(label, str) and label.strip():
            graph.add_node(node, type=kind, label=label)
        else:
            reject(f"Invalid type or label for extracted node {node!r}")

    for sentence in records(edges, "sentences"):
        for record in records(sentence, "edges"):
            source, target, guard = record.get("source"), record.get("target"), record.get("guard")
            if any(not isinstance(node, str) or node not in graph for node in (source, target)):
                reason = f"Extracted edge references an unknown node: {source!r} -> {target!r}"
                if fallback_changes is None:
                    raise ValueError(reason)
                fallback_changes.append(f"Discarded edge with an unknown endpoint: {source!r} -> {target!r}")
                continue
            if fallback_changes is not None and (
                graph.nodes[target]["type"] == "start" or graph.nodes[source]["type"] == "end"
            ):
                fallback_changes.append(f"Discarded edge entering start or leaving end: {source!r} -> {target!r}")
                continue
            if guard is not None and not isinstance(guard, str):
                reject(f"Invalid guard on extracted edge {source!r} -> {target!r}; treated as unguarded")
                guard = None
            attrs = {} if guard is None else {"label": guard}
            if graph.has_edge(source, target) and graph.edges[source, target] != attrs:
                reject(f"Conflicting guards on extracted edge {source!r} -> {target!r}; kept one transition")
                if graph.nodes[source]["type"] != "decision":
                    graph.edges[source, target].pop("label", None)
                continue
            graph.add_edge(source, target, **attrs)
    return graph


def repair_partial_flow(graph: nx.DiGraph, *, start: str | None) -> list[str]:
    """Preserve reachable activities and guarded self-loops in a partial diagram."""
    changes = []
    reachable = nx.descendants(graph, start) if start is not None else set()
    for node, attributes in list(graph.nodes(data=True)):
        if attributes["type"] in ("fork", "join") and graph.in_degree(node) == graph.out_degree(node) == 1:
            # An unresolved unary marker has no concurrency. Preserve the existing
            # route and any incoming decision guard without merging alternatives.
            source = next(graph.predecessors(node))
            target = next(graph.successors(node))
            if source != target and not graph.has_edge(source, target) and not graph.edges[node, target].get("label"):
                graph.add_edge(source, target, **graph.edges[source, node])
                graph.remove_node(node)
                changes.append(f"Bypassed single-branch {attributes['type']} {node!r}")
            continue
        if attributes["type"] != "action":
            continue
        outgoing = graph[node]
        if not outgoing and node in reachable:
            end = _add_synthetic_node(graph, f"partial-end-{node}", type="end")
            graph.add_edge(node, end)
            changes.append(f"Added partial end {end!r} after activity {node!r}")
        elif len(outgoing) == 2 and node in outgoing and all(
            isinstance(edge.get("label"), str) and edge["label"].strip() for edge in outgoing.values()
        ):
            decision = _add_synthetic_node(graph, f"repeat-check-{node}", type="decision", label="Repeat?")
            for target, edge in list(outgoing.items()):
                graph.add_edge(decision, target, **edge)
                graph.remove_edge(node, target)
            graph.add_edge(node, decision)
            changes.append(f"Moved guarded retry and exit from activity {node!r} to decision {decision!r}")
    return changes


def _add_synthetic_node(graph: nx.DiGraph, prefix: str, **attributes: str) -> str:
    node_id = prefix
    index = 2
    while node_id in graph:
        node_id = f"{prefix}-{index}"
        index += 1
    graph.add_node(node_id, **attributes)
    return node_id
