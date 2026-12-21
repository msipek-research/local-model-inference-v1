"""Collect per-sample snapshots for the sibling Pipeline Debugger viewer."""

import json
from pathlib import Path

from networkx import DiGraph

def _records(payload: object, key: str) -> list:
    value = payload.get(key) if isinstance(payload, dict) else None
    return value if isinstance(value, list) else []


def _metadata(record: dict) -> dict:
    fields = {"type": record.get("type"), "label": record.get("label"), "provenance": record.get("evidence")}
    return {key: value for key, value in fields.items() if isinstance(value, str)}


def _node_snapshot(payload: object) -> list[dict]:
    nodes = []
    used_ids = set()
    for index, record in enumerate(_records(payload, "nodes"), 1):
        if not isinstance(record, dict):
            continue
        node_id = record.get("id")
        if not isinstance(node_id, str) or not node_id.strip():
            node_id = f"n{index}"
        if node_id in used_ids:
            continue
        used_ids.add(node_id)
        nodes.append({"id": node_id, **_metadata(record)})
    return nodes


def _edge_snapshot(payload: object) -> list[dict]:
    edges = []
    for sentence in _records(payload, "sentences"):
        for record in _records(sentence, "edges"):
            if not isinstance(record, dict):
                continue
            source, target = record.get("source"), record.get("target")
            if not isinstance(source, str) or not source.strip() or not isinstance(target, str) or not target.strip():
                continue
            metadata = _metadata({**record, "label": record.get("guard")})
            edges.append({"id": record.get("id", f"e{len(edges) + 1}"), "source": source, "target": target, **metadata})
    return edges


class DebugTrace:
    """Record complete, independently viewable snapshots for one input."""

    def __init__(self) -> None:
        self.text = ""
        self.steps: list[dict] = []
        self._nodes: list[dict] = []
        self._edges: list[dict] = []

    def extraction(self, stage: str, payload: object, output: str, *, nodes: object = None) -> None:
        """Record an extraction or correction response alongside its current graph."""
        if stage == "nodes":
            self._nodes = _node_snapshot(payload)
            self._edges = []
        elif stage == "edges":
            if nodes is not None:
                self._nodes = _node_snapshot(nodes)
            self._edges = _edge_snapshot(payload)
        self._append(output)

    def graph(self, graph: DiGraph, output: str | None = None, *, nodes: object = None, edges: object = None) -> None:
        """Record the accepted graph, carrying provenance forward from its extraction."""
        node_metadata = {node["id"]: node for node in _node_snapshot(nodes)}
        edge_metadata = {(edge["source"], edge["target"]): edge for edge in _edge_snapshot(edges)}
        self._nodes = [
            {**node_metadata.get(str(node), {}), **_metadata(attrs), "id": str(node)}
            for node, attrs in graph.nodes(data=True)
        ]
        self._edges = [
            {**edge_metadata.get((str(source), str(target)), {}), **_metadata(attrs),
             "id": str(attrs.get("id", f"e{index}")), "source": str(source), "target": str(target)}
            for index, (source, target, attrs) in enumerate(graph.edges(data=True), 1)
        ]
        if output is None:
            output = self.steps[-1]["llm_output"] if self.steps else ""
        self._append(output)

    def _append(self, output: str) -> None:
        self.steps.append({"nodes": self._nodes, "edges": self._edges, "llm_output": output})

    def write(self, path: Path) -> None:
        """Save a viewer-compatible JSON file, including for early failures."""
        if not self.steps:
            self._append("")
        path.write_text(json.dumps({"text": self.text, "steps": self.steps}, ensure_ascii=False, indent=2), encoding="utf-8")
