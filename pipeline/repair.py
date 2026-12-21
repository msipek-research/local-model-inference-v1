"""Apply narrowly scoped corrections to an extraction."""

from collections.abc import Callable, Iterator
from copy import deepcopy
from itertools import count
from re import fullmatch, split

from evidence.json import extraction_schema, transition_schemas
from evidence.validation import ValidationFinding


_TEXT = {"type": "string"}
_NULLABLE_TEXT = {"type": ["string", "null"]}
_NODE_EDIT = {
    "type": "object", "required": ["id", "type", "label"], "additionalProperties": False,
    "properties": {"id": _TEXT, "type": {"enum": ["activity", "decision"]}, "label": _TEXT},
}
PARALLEL_NODE_REVIEW_FORMAT = {
    "type": "object", "required": ["remove"], "additionalProperties": False,
    "properties": {"remove": {"type": "array", "items": {
        "type": "object", "required": ["id"], "additionalProperties": False,
        "properties": {"id": _TEXT},
    }}},
}


def edge_edit_format(nodes: dict, neighbors: dict) -> dict:
    """Expose only existing edge IDs and require each operation's arguments."""
    def record(**fields):
        return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}

    def group(with_nodes: bool):
        operations = [
            record(op={"enum": ["add_edge"]}, **fields)
            for fields in transition_schemas(nodes, allow_node_edits=with_nodes)
        ]
        if neighbors:
            ids = {"enum": list(neighbors)}
            operations.append(record(op={"enum": ["remove_edge"]}, edge_id=ids))
            operations.append(record(op={"enum": ["set_guard"]}, edge_id=ids, guard=_NULLABLE_TEXT))
        edits = {"type": "array", "items": {"anyOf": operations}}
        if with_nodes:
            return record(node_edits={"type": "array", "minItems": 1, "items": _NODE_EDIT}, edits=edits)
        return record(edits=edits)

    return record(groups={"type": "array", "items": {"anyOf": [group(False), group(True)]}})


def remove_duplicate_nodes(payload: object) -> tuple[object, list[str]]:
    """Keep the first labeled node for each exact label and provenance pair."""
    if not isinstance(payload, dict) or not isinstance(payload.get("nodes"), list):
        return payload, []
    first_by_content = {}
    nodes, changes = [], []
    for node in payload["nodes"]:
        if isinstance(node, dict) and isinstance(node.get("label"), str) and node["label"].strip():
            provenance = node.get("provenance", node.get("evidence"))
            if provenance is None:
                # Without extracted provenance, equal labels alone do not prove duplication.
                nodes.append(node)
                continue
            key = (node["label"], repr(provenance))
            if key in first_by_content:
                changes.append(
                    f"Discarded duplicate node {node.get('id')!r}; kept first occurrence "
                    f"{first_by_content[key]!r} (label={node['label']!r}, provenance={provenance!r})"
                )
                continue
            first_by_content[key] = node.get("id")
        nodes.append(node)
    if not changes:
        return payload, []
    return {**payload, "nodes": nodes}, changes


def discard_model_boundaries(payload: object) -> tuple[object, list[str]]:
    """Remove model-supplied boundaries; the pipeline creates its own pair."""
    if not isinstance(payload, dict) or not isinstance(payload.get("nodes"), list):
        return payload, []
    nodes, changes = [], []
    for node in payload["nodes"]:
        if isinstance(node, dict) and node.get("type") in ("start", "end"):
            changes.append(f"Discarded model-supplied {node['type']} node {node.get('id')!r}")
            continue
        nodes.append(node)
    if not changes:
        return payload, []
    return {**payload, "nodes": nodes}, changes


def stabilize_nodes(payload: object) -> tuple[object, list[str]]:
    """Keep extraction IDs and normalize structural labels."""
    if not isinstance(payload, dict) or not isinstance(payload.get("nodes"), list):
        return payload, []
    records = payload["nodes"]
    used = {node["id"] for node in records if isinstance(node, dict)
            and isinstance(node.get("id"), str) and node["id"].strip()}
    seen = set()
    ids = (f"n{index}" for index in count(1))
    nodes, changes = [], []
    for record in records:
        if not isinstance(record, dict):
            nodes.append(record)
            continue
        node = record.copy()
        node_id = node.get("id")
        if not isinstance(node_id, str) or not node_id.strip() or node_id in seen:
            node_id = next(candidate for candidate in ids if candidate not in used)
            used.add(node_id)
        node["id"] = node_id
        seen.add(node_id)
        kind = node.get("type")
        if kind in ("start", "end", "fork", "join"):
            if node.get("label") is not None:
                changes.append(f"Cleared label on {kind} {node_id!r}")
            node["label"] = None
            node.setdefault("evidence", None)
            if payload.get("array_response") is True:
                node.setdefault("provenance", node["evidence"])
        nodes.append(node)
    payload, duplicate_changes = remove_duplicate_nodes({**payload, "nodes": nodes})
    nodes = payload["nodes"]
    changes.extend(duplicate_changes)
    return {**payload, "nodes": nodes}, changes


def apply_node_edits(nodes: dict, response: object, affected: set[str]) -> dict:
    """Replace only flagged node records within the affected region."""
    if not isinstance(response, dict) or not isinstance(response.get("edits"), list):
        return nodes
    records = {node["id"]: node for node in nodes["nodes"] if isinstance(node, dict)}
    replacements = {}
    for edit in response["edits"]:
        if not isinstance(edit, dict) or not isinstance(edit.get("id"), str) or edit["id"] not in affected:
            continue
        kind = edit.get("type")
        label = edit.get("label")
        structural = kind in ("start", "end", "fork", "join") and kind == records[edit["id"]].get("type")
        if (structural and label is None) or (
            kind in ("activity", "action", "decision") and isinstance(label, str) and label.strip()
            and records[edit["id"]].get("type") not in ("start", "end", "fork", "join")
        ):
            reasoning = records[edit["id"]].get("reasoning")
            replacements[edit["id"]] = {
                "type": "action" if kind == "activity" else kind,
                "label": label, "evidence": None,
                **({"provenance": None} if "provenance" in records[edit["id"]] else {}),
                "reasoning": reasoning if isinstance(reasoning, str) else "Targeted repair",
            }
    return {**nodes, "nodes": [
        {**node, **replacements.get(node["id"], {})} if isinstance(node, dict) else node
        for node in nodes["nodes"]
    ]}


def usable_nodes(payload: object, *, include_reasoning: bool = True) -> tuple[object, list[str]]:
    """Keep only records that can become nodes before asking for edge IDs."""
    if not isinstance(payload, dict) or not isinstance(payload.get("nodes"), list):
        return payload, []
    nodes, discarded = [], []
    for index, node in enumerate(payload["nodes"]):
        if isinstance(node, dict) and not extraction_schema(
            {"nodes": [node]}, "nodes", include_reasoning=include_reasoning,
        ):
            nodes.append(node)
        else:
            discarded.append(f"Discarded malformed node at index {index}")
    return {**payload, "nodes": nodes}, discarded


def _edge_rows(edges: object) -> dict:
    rows = {}
    if isinstance(edges, dict) and isinstance(edges.get("sentences"), list):
        for sentence_index, sentence in enumerate(edges["sentences"]):
            if not isinstance(sentence, dict) or not isinstance(sentence.get("edges"), list):
                continue
            for edge_index, edge in enumerate(sentence["edges"]):
                if isinstance(edge, dict):
                    rows[f"sentences[{sentence_index}].edges[{edge_index}]"] = edge
    return rows


def assign_edge_ids(edges: object, sequence: Iterator[int], *, fresh: bool = False) -> object:
    """Assign pipeline-owned IDs without reusing IDs of removed edges."""
    for edge in _edge_rows(edges).values():
        if fresh or "id" not in edge:
            edge["id"] = f"e{next(sequence)}"
    return edges


def remove_duplicate_edges(edges: object, report: Callable[[str], None]) -> object:
    """Keep distinct guards and provenance, and retain the first ID of an exact duplicate."""
    seen = set()
    duplicates = []
    for path, edge in _edge_rows(edges).items():
        key = tuple(repr(edge.get(field)) for field in ("source", "target", "guard", "evidence", "type"))
        if key in seen:
            duplicates.append(path)
        seen.add(key)
    if not duplicates:
        return edges
    copied = deepcopy(edges)
    for path in reversed(duplicates):
        indexes = fullmatch(r"sentences\[(\d+)\]\.edges\[(\d+)\]", path)
        sentence, edge = map(int, indexes.groups())
        record = copied["sentences"][sentence]["edges"].pop(edge)
        report(f"Removed duplicate transition {record.get('id')!r} from {record.get('source')!r} to {record.get('target')!r}")
    return copied


def edge_finding_ids(edges: object, findings: list[dict]) -> list[dict]:
    """Translate validator positions into stable references for the repair prompt."""
    ids_by_path = {path: edge["id"] for path, edge in _edge_rows(edges).items()}
    for finding in findings:
        path = finding["path"]
        edge_path = path if path in ids_by_path else path.rsplit(".", 1)[0]
        if edge_path in ids_by_path:
            finding["edge_id"] = ids_by_path[edge_path]
            del finding["path"]
        for edge_path, edge_id in sorted(ids_by_path.items(), key=lambda item: -len(item[0])):
            finding["message"] = finding["message"].replace(f"{edge_path}.guard", edge_id).replace(edge_path, edge_id)
    return findings


def edge_context(edges: object, nodes: object, findings: list[ValidationFinding]) -> tuple[set[str], dict]:
    """Find the affected node IDs and the edges touching them."""
    rows = _edge_rows(edges)
    records = nodes.get("nodes", []) if isinstance(nodes, dict) else []
    if not isinstance(records, list):
        records = []
    known_ids = {node["id"] for node in records if isinstance(node, dict) and isinstance(node.get("id"), str)}
    affected = set()
    named_rows = set()
    for finding in findings:
        if finding.rule == "edge_connectivity":
            # A disconnected step may belong between two otherwise reachable
            # neighbors. Show the shortcut so it can be replaced atomically.
            named_rows.update(rows)
            affected.update(subject.partition(":")[2] for subject in finding.subjects)
            continue
        path = finding.path.rsplit(".", 1)[0] if finding.path.endswith((".source", ".target", ".guard", ".evidence")) else finding.path
        if path in rows:
            named_rows.add(path)
            edge = rows[path]
            affected.update(value for value in (edge.get("source"), edge.get("target")) if isinstance(value, str) and value in known_ids)
        elif match := fullmatch(r"nodes\[(\d+)\]", path):
            index = int(match[1])
            if index < len(records) and isinstance(records[index], dict) and isinstance(records[index].get("id"), str):
                affected.add(records[index]["id"])
        else:
            affected.update(node_id for node_id in known_ids if repr(node_id) in finding.message)
    neighbors = {
        edge["id"]: edge for path, edge in rows.items()
        if path in named_rows or any(isinstance(edge.get(key), str) and edge[key] in affected for key in ("source", "target"))
    }
    return affected, neighbors


def relevant_sentences(description: str, nodes: object, affected: set[str], neighbors: dict) -> str:
    """Select sentences supported by extraction evidence and include nearby context."""
    records = nodes.get("nodes", []) if isinstance(nodes, dict) else []
    records = records if isinstance(records, list) else []
    quotes = [edge.get("evidence") for edge in neighbors.values()]
    quotes.extend(node.get("evidence") for node in records if isinstance(node, dict)
                  and isinstance(node.get("id"), str) and node["id"] in affected)
    sentences = split(r"(?<=[.!?])\s+", description.strip())
    anchors = [index for index, sentence in enumerate(sentences)
               if any(isinstance(quote, str) and quote and quote.casefold() in sentence.casefold() for quote in quotes)]
    return "\n".join(f"{index + 1}. {sentence}" for index, sentence in enumerate(sentences)
                     if not anchors or any(abs(index - anchor) <= 1 for anchor in anchors))


def _edge_group_nodes(nodes, edits, affected, reserved_ids):
    """Allow a group to fix a misclassified node or add one evidenced missing step."""
    if not isinstance(edits, list) or not all(isinstance(edit, dict) for edit in edits):
        raise ValueError("expected a node_edits array of objects")
    if not edits:
        return nodes, None
    records = {node["id"]: node for node in nodes["nodes"]
               if isinstance(node, dict) and isinstance(node.get("id"), str)}
    pending = []
    new_id = None
    for edit in edits:
        node_id, kind, label = (edit.get(key) for key in ("id", "type", "label"))
        if (kind not in ("activity", "decision") or not isinstance(label, str) or not label.strip()
        ):
            raise ValueError("node edits need an activity or decision with a nonblank label")
        if node_id == "new" and new_id is None:
            if any(node.get("label") == label for node in records.values()):
                raise ValueError(f"new node duplicates label {label!r}")
            new_id = next(f"repair-node-{i}" for i in count(1)
                          if f"repair-node-{i}" not in records and f"repair-node-{i}" not in reserved_ids)
            continue
        if (not isinstance(node_id, str) or node_id not in records or node_id not in affected
                or records[node_id].get("type") not in ("action", "decision")):
            raise ValueError(f"node {node_id!r} is outside the affected activity and decision records")
        pending.append(edit)
    updated = apply_node_edits(nodes, {"edits": pending}, affected)
    if new_id is not None:
        item = next(edit for edit in edits if edit["id"] == "new")
        updated["nodes"].append({
            "id": new_id, "type": "action" if item["type"] == "activity" else "decision",
            "label": item["label"], "evidence": None,
            "reasoning": "Targeted repair",
        })
    return updated, new_id


def apply_edge_edits(
    edges: dict, response: object, affected: set[str], neighbors: dict, nodes: object, *,
    description: str = "",
    reject: Callable[[dict, dict, object, object], str | None] = lambda before, after, nodes, candidate_nodes: None,
    report: Callable[[str], None] = lambda message: None,
) -> dict:
    """Apply a group atomically after checking each operation and the candidate graph."""
    if not isinstance(response, dict) or not isinstance(response.get("groups"), list):
        report("Rejected response: expected an object with a groups array")
        return edges
    current = edges
    reserved_ids = {edge[field] for edge in _edge_rows(edges).values() for field in ("source", "target")
                    if isinstance(edge.get(field), str)}
    if not response["groups"]:
        report("No edit groups proposed")
    for index, group in enumerate(response["groups"], 1):
        if not isinstance(group, dict) or not isinstance(group.get("edits"), list):
            report(f"Rejected group {index}: expected an edits array")
            continue
        try:
            candidate_nodes, new_id = _edge_group_nodes(
                nodes, group.get("node_edits", []), affected, reserved_ids
            )
            updated = _edit_group_edges(current, group["edits"], neighbors, candidate_nodes, affected, new_id)
        except ValueError as error:
            report(f"Rejected group {index}: {error}. Group: {group!r}")
            continue

        problem = (
            "no change" if updated == current and candidate_nodes == nodes
            else reject(current, updated, nodes, candidate_nodes)
        )
        if problem is not None:
            report(f"Rejected group {index}: {problem}. Group: {group!r}")
        else:
            current = updated
            if candidate_nodes is not nodes:
                nodes["nodes"] = candidate_nodes["nodes"]
            detail = f" (assigned 'new' to {new_id!r})" if new_id is not None else ""
            report(f"Applied group {index}{detail}: {group!r}")
    return current


def _edit_group_edges(
    edges: dict,
    edits: list,
    neighbors: dict,
    candidate_nodes: object,
    affected: set[str],
    new_id: str | None,
) -> dict:
    records = candidate_nodes.get("nodes", []) if isinstance(candidate_nodes, dict) else []
    known_ids = {node["id"] for node in records if isinstance(node, dict) and isinstance(node.get("id"), str)}
    group_scope = affected | ({new_id} if new_id is not None else set())
    updated = deepcopy(edges)
    rows = {edge["id"]: edge for edge in _edge_rows(updated).values()}
    removals = set()
    additions = []

    for edit in edits:
        if not isinstance(edit, dict):
            raise ValueError(f"expected an edit object, got {edit!r}")
        operation, edge_id = edit.get("op"), edit.get("edge_id")
        if operation == "add_edge":
            additions.append(_new_edge(edit, known_ids, group_scope, new_id))
            continue
        if not isinstance(edge_id, str) or edge_id not in neighbors or edge_id not in rows or edge_id in removals:
            raise ValueError(f"{operation!r} references an unavailable neighboring edge {edge_id!r}")

        if operation == "remove_edge":
            removals.add(edge_id)
        elif operation == "set_guard" and "guard" in edit and isinstance(edit["guard"], (str, type(None))):
            rows[edge_id]["guard"] = edit["guard"]
        else:
            raise ValueError(f"unsupported operation or invalid fields for {operation!r} on {edge_id!r}")

    if new_id is not None and not any(
        new_id in (edge["source"], edge["target"]) and {edge["source"], edge["target"]} & affected
        for edge in additions
    ):
        raise ValueError("new node must connect to an affected existing node")

    for sentence in updated["sentences"]:
        sentence["edges"] = [edge for edge in sentence["edges"] if edge.get("id") not in removals]
    if additions:
        if not updated["sentences"]:
            updated["sentences"].append({"edges": []})
        updated["sentences"][-1]["edges"].extend(additions)
    return updated


def _new_edge(edit: dict, known_ids: set[str], group_scope: set[str], new_id: str | None) -> dict:
    source, target = edit.get("source"), edit.get("target")
    if new_id is not None:
        source = new_id if source == "new" else source
        target = new_id if target == "new" else target
    guard = edit.get("guard")
    if not (
        isinstance(source, str) and isinstance(target, str)
        and {source, target} <= known_ids and {source, target} & group_scope
        and (guard is None or isinstance(guard, str))
    ):
        raise ValueError(
            f"invalid addition {source!r} -> {target!r}: check endpoints, affected nodes and guard"
        )
    return {
        "source": source, "target": target, "guard": guard, "evidence": None,
        "type": "transition", "reasoning": "Targeted repair",
    }
