from collections.abc import Mapping
from dataclasses import dataclass

import networkx as nx

from .similarity import Similarity, exact_label_similarity, node_similarity


@dataclass(frozen=True)
class Scores:
    precision: float
    recall: float
    f1: float


def score_nodes(
    predicted: nx.DiGraph,
    reference: nx.DiGraph,
    similarity: Similarity = exact_label_similarity,
    threshold: float = 1.0,
) -> Scores:
    """Score nodes only when their types agree and their labels are similar."""
    return _score(
        list(predicted.nodes.values()), list(reference.nodes.values()),
        lambda left, right: node_similarity(left, right, similarity),
        threshold,
    )


def score_edges(
    predicted: nx.DiGraph,
    reference: nx.DiGraph,
    similarity: Similarity = exact_label_similarity,
    threshold: float = 1.0,
) -> Scores:
    """Score edge labels together with their directional endpoint labels and types."""
    def edge_similarity(left: Mapping[str, object], right: Mapping[str, object]) -> float:
        for endpoint in ("source", "target"):
            if left.get(f"{endpoint}_type") != right.get(f"{endpoint}_type"):
                return -1.0

        components = [
            similarity(
                {"label": left.get("source_label")}, {"label": right.get("source_label")}
            ),
            similarity(
                {"label": left.get("target_label")}, {"label": right.get("target_label")}
            ),
        ]
        if left.get("label") is not None or right.get("label") is not None:
            components.append(similarity(left, right))
        return sum(components) / len(components)

    return _score(
        [
            _edge_attributes(predicted, source, target, attrs)
            for source, target, attrs in predicted.edges(data=True)
        ],
        [
            _edge_attributes(reference, source, target, attrs)
            for source, target, attrs in reference.edges(data=True)
        ],
        edge_similarity,
        threshold,
    )


def _edge_attributes(
    graph: nx.DiGraph, source, target, attributes: Mapping[str, object]
) -> dict[str, object]:
    return {
        **attributes,
        "source_type": graph.nodes[source].get("type"),
        "source_label": graph.nodes[source].get("label"),
        "target_type": graph.nodes[target].get("type"),
        "target_label": graph.nodes[target].get("label"),
    }


def _score(
    predicted: list[Mapping[str, object]],
    reference: list[Mapping[str, object]],
    similarity: Similarity,
    threshold: float,
) -> Scores:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Similarity threshold must be between 0 and 1")
    if not predicted and not reference:
        return Scores(1.0, 1.0, 1.0)

    # Disjoint index ranges keep predicted and reference elements separate.
    predicted_count = len(predicted)
    reference_count = len(reference)
    predicted_ids = range(predicted_count)
    candidates = nx.Graph()
    candidates.add_nodes_from(range(predicted_count + reference_count))
    candidates.add_edges_from(
        (predicted_id, reference_id)
        for predicted_id, predicted_attrs in enumerate(predicted)
        for reference_id, reference_attrs in enumerate(reference, start=predicted_count)
        if similarity(predicted_attrs, reference_attrs) >= threshold
    )
    matching = nx.bipartite.maximum_matching(candidates, top_nodes=predicted_ids)
    matched_pairs = sum(node_id in matching for node_id in predicted_ids)
    return Scores(
        precision=matched_pairs / predicted_count if predicted_count else 0.0,
        recall=matched_pairs / reference_count if reference_count else 0.0,
        f1=2 * matched_pairs / (predicted_count + reference_count),
    )
