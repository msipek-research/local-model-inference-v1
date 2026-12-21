from .validation import ValidationFinding


EXTRACTED_NODE_TYPES = {"activity", "decision", "fork", "join"}
EDGE_TYPE = "transition"

_TEXT = {"type": "string"}
_OPTIONAL_TEXT = {"type": ["string", "null"]}


def _array_schema(properties: dict, *, min_items: int = 0) -> dict:
    schema = {"type": "array", "items": {
        "type": "object", "properties": properties, "required": list(properties),
        "additionalProperties": False,
    }}
    if min_items:
        schema["minItems"] = min_items
    return schema


_NODE_PROPERTIES = {
    "reasoning": _TEXT, "label": _OPTIONAL_TEXT,
    "type": {"enum": sorted(EXTRACTED_NODE_TYPES)},
}


def node_extraction_format(*, include_reasoning: bool) -> dict:
    node_properties = dict(_NODE_PROPERTIES)
    if not include_reasoning:
        node_properties.pop("reasoning")
    return _array_schema(node_properties)


def transition_schemas(nodes: dict, *, allow_node_edits: bool = False) -> list[dict]:
    """Constrain endpoint direction and guard type using this sample's inventory."""
    records = [node for node in nodes["nodes"] if isinstance(node, dict) and isinstance(node.get("id"), str)]
    targets = [node["id"] for node in records if node.get("type") != "start"]
    sources = [node for node in records if node.get("type") != "end"]
    if allow_node_edits:
        # A coordinated repair may introduce a decision or change a source's type.
        return [{
            "source": {"enum": [node["id"] for node in sources] + ["new"]},
            "target": {"enum": targets + ["new"]},
            "guard": _OPTIONAL_TEXT,
        }]
    variants = []
    for decision in (False, True):
        ids = [node["id"] for node in sources if (node.get("type") == "decision") == decision]
        if ids:
            variants.append({
                "source": {"enum": ids}, "target": {"enum": targets},
                "guard": {"type": "string", "minLength": 1} if decision else {"type": "null"},
            })
    return variants


def edge_extraction_format(nodes: dict, *, include_reasoning: bool) -> dict:
    """Make every nonterminal node an explicit question about its successors."""
    records = [node for node in nodes["nodes"] if isinstance(node, dict) and isinstance(node.get("id"), str)]
    targets = [node["id"] for node in records if node.get("type") != "start"]
    outgoing = {}
    for node in records:
        source, kind = node["id"], node.get("type")
        if kind == "end":
            continue
        # A self-loop on an activity would consume its only way out.
        branches = kind in ("decision", "fork")
        choices = [target for target in targets if target != source or kind == "decision"]
        fields = {"reasoning": _TEXT} if include_reasoning else {}
        if kind == "decision":
            fields["guard"] = {"type": "string", "minLength": 1}
        fields["target"] = {"enum": choices}
        routes = _array_schema(fields, min_items=2 if branches else 1)
        routes["maxItems"] = max(routes["minItems"], len(choices)) if branches else 1
        outgoing[source] = routes
    return {"type": "object", "properties": outgoing, "required": list(outgoing), "additionalProperties": False}


def normalize_extraction(value: object, stage: str) -> object:
    """Map node lists and per-source route lists to internal graph records."""
    if stage == "edges" and isinstance(value, dict) and "sentences" not in value:
        if all(isinstance(routes, list) and all(isinstance(route, dict) for route in routes)
               for routes in value.values()):
            value = [
                {**route, "source": source, "guard": route.get("guard"), "type": EDGE_TYPE}
                for source, routes in value.items() for route in routes
            ]
    if not isinstance(value, list):
        return value
    if stage == "nodes":
        nodes = []
        for node in value:
            if not isinstance(node, dict):
                nodes.append(node)
                continue
            kind = node.get("type")
            nodes.append({**node, "type": "action" if kind == "activity" else kind,
                          "evidence": None})
        return {"nodes": nodes, "array_response": True}
    return {"sentences": [{"edges": [
        {**edge, "type": edge.get("type", ""), "evidence": None}
        if isinstance(edge, dict) else edge for edge in value
    ]}], "array_response": True}


def extraction_schema(value: object, stage: str, *, include_reasoning: bool = True) -> list[ValidationFinding]:
    """Report malformed payloads so the correction prompt can repair them."""
    if isinstance(value, str):
        return [ValidationFinding("schema", stage, "Expected valid JSON. Return the complete extraction.")]
    key = "nodes" if stage == "nodes" else "sentences"
    records = value.get(key) if isinstance(value, dict) else None
    if not isinstance(records, list) or any(not isinstance(record, dict) for record in records):
        return [ValidationFinding("schema", key, f"Expected an array of {key} objects.")]
    findings = []
    array_response = value.get("array_response") is True
    if stage == "nodes":
        allowed_types = (*EXTRACTED_NODE_TYPES, "action")
        for index, node in enumerate(records):
            kind, label = node.get("type"), node.get("label")
            valid_label = isinstance(label, str) and bool(label.strip()) if kind in ("action", "activity", "decision") else label is None
            if kind not in allowed_types or not valid_label:
                findings.append(ValidationFinding("schema", f"nodes[{index}]", "Use a supported node type and its required label."))
            if array_response and (
                (include_reasoning and not isinstance(node.get("reasoning"), str))
                or "label" not in node
            ):
                fields = "reasoning and label" if include_reasoning else "label"
                findings.append(ValidationFinding("schema", f"nodes[{index}]", f"Include {fields}."))
    else:
        if array_response and not any(
            isinstance(sentence.get("edges"), list) and sentence["edges"]
            for sentence in records
        ):
            findings.append(ValidationFinding(
                "schema", "edges", "Return at least one transition between the provided process nodes."
            ))
        for index, sentence in enumerate(records):
            edges = sentence.get("edges")
            if not isinstance(edges, list):
                findings.append(ValidationFinding("schema", f"sentences[{index}].edges", "Expected an array of transitions."))
                continue
            for edge_index, edge in enumerate(edges):
                if not isinstance(edge, dict) or edge.get("type", EDGE_TYPE) != EDGE_TYPE or not isinstance(edge.get("guard"), (str, type(None))):
                    findings.append(ValidationFinding("schema", f"sentences[{index}].edges[{edge_index}]", "Expected a transition with a string or null guard."))
                elif array_response and "type" in edge and (
                    (include_reasoning and not isinstance(edge.get("reasoning"), str))
                    or "source" not in edge or "target" not in edge or "guard" not in edge
                ):
                    fields = "reasoning, source, target, and guard" if include_reasoning else "source, target, and guard"
                    findings.append(ValidationFinding("schema", f"sentences[{index}].edges[{edge_index}]", f"Include {fields}."))
    return findings
