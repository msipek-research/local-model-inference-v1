"""Behavioral matching from LADEX Algorithm 1 and Section 5.2."""

from collections import deque
from collections.abc import Hashable

from networkx import DiGraph

from .similarity import Similarity, node_similarity


def _initial_node(graph: DiGraph) -> Hashable | None:
    starts = [node for node, attrs in graph.nodes(data=True) if attrs.get("type") == "start"]
    return starts[0] if len(starts) == 1 else None


def _coverage(
    source: DiGraph,
    target: DiGraph,
    initial_pair: tuple[Hashable, Hashable],
    similarity: Similarity,
    minimum_step_similarity: float,
) -> float:
    matching = set()
    pending = deque([initial_pair])
    while pending:
        left, right = pending.popleft()
        if (left, right) in matching:
            continue
        matching.add((left, right))
        for successor, edge in source[left].items():
            best_match, best_score = None, minimum_step_similarity
            for candidate, candidate_edge in target[right].items():
                if source.nodes[successor].get("type") != target.nodes[candidate].get("type"):
                    continue
                score = node_similarity(source.nodes[successor], target.nodes[candidate], similarity)
                if edge.get("label") or candidate_edge.get("label"):
                    score = (score + similarity(edge, candidate_edge)) / 2
                if score >= best_score:
                    best_match, best_score = candidate, score
            if best_match is not None:
                pending.append((successor, best_match))
    return len({left for left, _ in matching}) / len(source)


def semantic_scores(
    predicted: DiGraph,
    reference: DiGraph,
    similarity: Similarity,
    minimum_step_similarity: float = 0.0,
) -> tuple[float, float]:
    """Return correctness and completeness over the original graphs."""
    predicted_start = _initial_node(predicted)
    reference_start = _initial_node(reference)
    if predicted_start is None or reference_start is None:
        return 0.0, 0.0
    return (
        _coverage(predicted, reference, (predicted_start, reference_start), similarity, minimum_step_similarity),
        _coverage(reference, predicted, (reference_start, predicted_start), similarity, minimum_step_similarity),
    )
