"""Enumerate small, fully connected alternatives without guessing execution order."""

from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass

import networkx as nx

from evidence.digraph import extracted_to_digraph, insert_missing_joins
from evidence.validation import validate_edges
from puml.digraph_to_puml import digraph_to_puml


@dataclass
class ConnectivityCandidate:
    change: str
    edges: dict


def _preserves_continuation(
    graph: nx.DiGraph, region: set[str], entry: str, target: str, tail: str | None,
) -> bool:
    """Can we insert this region without making the original target optional?

    Work backwards from the target, stopping at the boundary of the inserted
    region. A fork runs every branch, so one branch guarantees the target.
    For a choice, every alternative must guarantee it.
    """
    guaranteed = {target}
    if tail is not None:
        guaranteed.add(tail)  # The proposed splice links the loose end to target.

    pending = list(guaranteed)
    while pending:
        for node in graph.predecessors(pending.pop()):
            if node not in region or node in guaranteed:
                continue
            if graph.nodes[node]["type"] == "fork" or guaranteed.issuperset(graph[node]):
                guaranteed.add(node)
                pending.append(node)
    return entry in guaranteed


def _reroutes(graph: nx.DiGraph) -> Iterator[tuple[str, str | None, str, str | None]]:
    """Yield source, old target, new target and optional tail to reconnect."""
    reachable = nx.descendants(graph, "start") | {"start"}
    unreachable = set(graph) - reachable
    blocked = set(graph) - nx.ancestors(graph, "end") - {"end"}

    if unreachable:
        # One incoming link can only cover a region reachable from one entry.
        region = graph.subgraph(unreachable)
        entries = [node for node in graph if node in unreachable
                   and len(nx.descendants(region, node)) == len(unreachable) - 1]
    else:
        # A reachable cycle may be trapped even if another branch reaches end.
        entries = [node for node in graph if node not in blocked and node != "start"]

    tails = [node for node in unreachable if graph.out_degree(node) == 0 and node != "end"]
    tail = tails[0] if len(tails) == 1 else None
    for source in graph:
        if source not in reachable or source == "end" or (not unreachable and source not in blocked):
            continue
        for entry in entries:
            if source == entry or graph.has_edge(source, entry):
                continue
            if not graph.out_degree(source):
                yield source, None, entry, None
            for target in graph.successors(source):
                # Only a trapped route needs a replacement exit. On a working
                # route, the new fragment must lead back to its continuation.
                if target not in blocked and not _preserves_continuation(graph, unreachable, entry, target, tail):
                    continue
                yield source, target, entry, tail


def _candidate(edges: dict, source: str, old: str | None, target: str, tail: str | None) -> ConnectivityCandidate:
    draft = deepcopy(edges)
    rows = draft["sentences"]

    def link(left, right):
        rows[-1]["edges"].append({
            "source": left, "target": right, "guard": None, "type": "transition",
            "evidence": None, "reasoning": "Selected connectivity repair.",
        })

    if old is None:
        link(source, target)
        change = f"Add {source} -> {target}"
    else:
        edge = next(e for row in rows for e in row["edges"] if e["source"] == source and e["target"] == old)
        change = f"Redirect {edge.pop('id')} from {source} -> {old} to {source} -> {target}"
        edge["target"] = target
        if tail is not None:
            link(tail, old)
            change += f", then connect {tail} -> {old}"
    return ConnectivityCandidate(change, draft)


def connectivity_candidates(nodes: dict, edges: dict, description: str) -> dict[str, ConnectivityCandidate]:
    """Offer repairs that preserve working routes and render without fallback."""
    graph = extracted_to_digraph(nodes, edges)
    choices = {}
    for reroute in _reroutes(graph):
        candidate = _candidate(edges, *reroute)
        if any(validate_edges(candidate.edges, nodes, description)):
            continue
        trial = extracted_to_digraph(nodes, candidate.edges)
        insert_missing_joins(trial)
        try:
            digraph_to_puml(trial)
        except (ValueError, TypeError, AttributeError, RecursionError):
            continue
        choices[f"c{len(choices) + 1}"] = candidate
    return choices
