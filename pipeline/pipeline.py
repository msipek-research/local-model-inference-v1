import json
import logging
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from itertools import count
from pathlib import Path
from re import DOTALL, fullmatch, split
from string import Template
from typing import TypeVar
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from networkx import DiGraph, descendants

from evidence.digraph import complete_boundary_edges, extracted_to_digraph, insert_missing_joins, repair_partial_flow
from evidence.json import (
    EXTRACTED_NODE_TYPES, edge_extraction_format, node_extraction_format, extraction_schema, normalize_extraction,
)
from evidence.validation import ValidationFinding, validate_edges, validate_nodes
from puml.activity_renderer import ActivityUmlRenderer
from puml.digraph_to_puml import digraph_to_puml, partial_digraph_to_puml

from .connectivity import connectivity_candidates
from .debugging import DebugTrace
from .repair import (
    PARALLEL_NODE_REVIEW_FORMAT, edge_edit_format,
    apply_edge_edits, assign_edge_ids,
    edge_context, edge_finding_ids, relevant_sentences,
    discard_model_boundaries, remove_duplicate_edges, remove_duplicate_nodes,
    stabilize_nodes, usable_nodes,
)


_PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
_Artifact = TypeVar("_Artifact")
_MAX_EXTRACTION_CORRECTIONS = 5
_GENERATION_TIMEOUT_SECONDS = 120
_GENERATION_TEMPERATURE = 0


def _node_repair_format(include_reasoning: bool) -> dict:
    properties = {
        "id": {"type": "string"}, "reasoning": {"type": "string"},
        "label": {"type": ["string", "null"]},
        "type": {"enum": sorted(EXTRACTED_NODE_TYPES)},
    }
    if not include_reasoning:
        properties.pop("reasoning")
    return {"type": "array", "items": {
        "type": "object", "required": list(properties), "additionalProperties": False,
        "properties": properties,
    }}


def _has_usable_nodes(nodes: object, include_reasoning: bool = True) -> bool:
    usable, _ = usable_nodes(nodes, include_reasoning=include_reasoning)
    return isinstance(usable, dict) and bool(usable.get("nodes"))


def _has_edge_list(edges: object) -> bool:
    return isinstance(edges, dict) and isinstance(edges.get("sentences"), list)


@dataclass
class PipelineConfig:
    ollama_endpoint: str = "http://localhost:11434/api"
    model: str = "granite4.1:3b"
    output_dir: Path = Path("./output")
    max_repair_attempts: int = _MAX_EXTRACTION_CORRECTIONS


class BasePipeline:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.logger = logging.Logger(type(self).__name__, level=logging.INFO)
        self.logger.addHandler(logging.NullHandler())
        self.on_stage: Callable[[str], None] | None = None
        self.debug_trace: DebugTrace | None = None
        self.refinement_counts = {"nodes": 0, "edges": 0}
        self.partial_result = False

    def report_stage(self, stage: str) -> None:
        """Record progress and notify the runner when a callback is installed."""
        self.logger.info("Stage: %s", stage)
        if self.on_stage is not None:
            self.on_stage(stage)

    def render_prompt(self, name: str, /, **parameters: object) -> str:
        """Load a named .txt prompt and substitute its $parameter placeholders."""
        if not fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError(f"Invalid prompt template name: {name!r}")
        source = (_PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8")
        return Template(source).substitute(parameters)

    def prompt_name(self, name: str) -> str:
        return name

    def process(self, input: str) -> str:
        """Transforms a process description in natural language into corresponding PlantUML code.

        Args:
            input: Textual description of a process.

        Returns:
            PlantUML code of an activity diagram describing the process."""
        return ""

    def process_attempt(self, description: str) -> str:
        """Run one fresh attempt of this pipeline for a sample."""
        return self.process(description)


    def _generate(self, prompt: str, *, json_output: bool | dict = False) -> str:
        """Call Ollama and return generated text with any outer code fence removed."""
        endpoint = self.config.ollama_endpoint.rstrip("/")
        if not endpoint.endswith("/api"):
            endpoint += "/api"
        payload = {
            "model": self.config.model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {"temperature": _GENERATION_TEMPERATURE},
        }
        if json_output:
            payload["format"] = "json" if json_output is True else json_output
        request = Request(
            f"{endpoint}/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        self.logger.info("Ollama generation request (%s)\n%s", self.config.model, prompt)
        try:
            with urlopen(request, timeout=_GENERATION_TIMEOUT_SECONDS) as response:
                body = response.read().decode("utf-8", errors="replace")
        except HTTPError as error:
            with error:
                self.logger.error("Ollama HTTP %s\n%s", error.code, error.read().decode("utf-8", errors="replace"))
            raise
        try:
            result = json.loads(body)
        except ValueError:
            self.logger.error("Invalid Ollama response\n%s", body)
            raise

        done_reason = result.get("done_reason") if isinstance(result, dict) else None
        self.logger.info("Ollama generation done_reason: %r", done_reason)

        source = result.get("response") if isinstance(result, dict) else None
        if not isinstance(source, str) or not source.strip():
            self.logger.error("Ollama response contained no generated text\n%s", body)
            raise ValueError("Expected generated text from Ollama")
        self.logger.info("Ollama generation output\n%s", source)
        source = source.strip()
        if fenced := fullmatch(r"```[^\n]*\n(.*?)\n```", source, flags=DOTALL):
            return fenced[1].strip()
        return source


class Baseline(BasePipeline):
    """Baseline solution relying on a single prompt"""

    def process(self, input: str) -> str:
        """Generate PlantUML with one model call."""
        self.report_stage("Generating PlantUML")
        return self._generate(self.render_prompt("baseline_prompt", description=input))


class OurPipeline(BasePipeline):
    """Extract and validate control flow before rendering it as PlantUML."""

    _refine_nodes = True
    _include_reasoning = True

    def __init__(self, config: PipelineConfig) -> None:
        super().__init__(config)
        self.validation_findings: list[ValidationFinding] = []

    def process(self, input: str) -> str:
        """Extract, refine, and render the control flow described by the input."""
        return self._process(input)

    def _process(self, description: str) -> str:
        self.validation_findings.clear()
        self.partial_result = False
        self.refinement_counts.update(nodes=0, edges=0)
        configured_limit = self.config.max_repair_attempts
        if configured_limit < 0:
            raise ValueError("max_repair_attempts must be non-negative")
        repair_limit = min(configured_limit, _MAX_EXTRACTION_CORRECTIONS)
        nodes, edges = self._extract_control_flow(description, repair_limit)
        graph = self._build_graph(nodes, edges)
        if self.debug_trace is not None:
            self.debug_trace.graph(graph, nodes=nodes, edges=edges)
        return self._render_graph(graph)

    def _extract_control_flow(self, description: str, repair_limit: int) -> tuple[object, object]:
        nodes = self._extract_validated_nodes(description, repair_limit)
        nodes = self._inject_fixed_boundaries(nodes)
        interior_nodes = [
            node for node in nodes["nodes"]
            if isinstance(node, dict) and node.get("type") not in ("start", "end")
        ]
        if interior_nodes:
            edges = self._extract_validated_edges(description, nodes, repair_limit)
        else:
            self.logger.warning("No interior nodes remain; connecting start directly to end")
            edge = {
                "id": "e1", "source": "start", "target": "end", "guard": None,
                "evidence": None, "type": "transition",
            }
            if self._include_reasoning:
                edge["reasoning"] = "Deterministic empty-process connection."
            edges = {"sentences": [{"edges": [edge]}]}

        return nodes, edges

    def _inject_fixed_boundaries(self, nodes: object) -> dict:
        """Create the fixed boundary nodes that edge extraction can reference."""
        records = nodes.get("nodes", []) if isinstance(nodes, dict) else []
        records = [node for node in records if isinstance(node, dict)] if isinstance(records, list) else []
        records = [node for node in records if node.get("type") not in ("start", "end")]
        used_ids: set[str] = set()
        next_sequence_id = 1
        normalized_records = []
        for record in records:
            node = record.copy()
            node_id = node.get("id")
            if not isinstance(node_id, str) or not node_id.strip() or node_id in {"start", "end"} or node_id in used_ids:
                while f"n{next_sequence_id}" in used_ids:
                    next_sequence_id += 1
                node_id = f"n{next_sequence_id}"
                next_sequence_id += 1
                node["id"] = node_id
                self.logger.info("Node normalization: Assigned sequence ID %s before edge extraction", node_id)
            used_ids.add(node_id)
            normalized_records.append(node)
        records = normalized_records
        boundary_fields = {"label": None, "evidence": None}
        if self._include_reasoning:
            boundary_fields["reasoning"] = "Deterministic process boundary."
        start_node = {"id": "start", "type": "start", **boundary_fields}
        end_node = {"id": "end", "type": "end", **boundary_fields}
        self.logger.info("Added fixed process boundary nodes: start, end")
        return {**(nodes if isinstance(nodes, dict) else {}), "nodes": [start_node, *records, end_node]}

    def _build_graph(self, nodes: object, edges: object) -> DiGraph:
        self.report_stage("Building graph")
        fallback_changes: list[str] = []
        graph = extracted_to_digraph(nodes, edges, fallback_changes=fallback_changes)
        start = next(
            (node for node, attributes in graph.nodes(data=True) if attributes["type"] == "start"),
            None,
        )
        if start is not None:
            reachable = {start} | descendants(graph, start)
            for node, attributes in graph.nodes(data=True):
                if node not in reachable and attributes["type"] == "action":
                    fallback_changes.append(f"Pruned unreachable activity {node!r}")
            graph = graph.subgraph(reachable).copy()

        fallback_changes.extend(repair_partial_flow(graph, start=start))
        self.partial_result |= bool(fallback_changes)
        for change in fallback_changes:
            self.logger.warning("Partial graph repair: %s", change)
        for change in insert_missing_joins(graph):
            self.logger.info("Graph repair: %s", change)
        for index, attributes in enumerate(graph.edges.values(), 1):
            attributes["id"] = f"e{index}"
        return graph

    def _render_graph(self, graph: DiGraph) -> str:
        self.report_stage("Converting graph to PlantUML AST")
        renderer = ActivityUmlRenderer()
        try:
            diagram = digraph_to_puml(graph)
            rendered = renderer.render(diagram)
        except (ValueError, TypeError, AttributeError, RecursionError) as error:
            self.partial_result = True
            self.logger.warning("Rendering a partial path after structured conversion failed: %s", error)
            rendered = renderer.render(partial_digraph_to_puml(graph))

        self.report_stage("Rendering PlantUML")
        if self.partial_result:
            rendered = rendered.replace("@startuml\n", "@startuml\n' Partial diagram\n", 1)
        return rendered

    def _prepare_nodes(self, nodes: object, description: str) -> object:
        nodes, boundary_changes = discard_model_boundaries(nodes)
        for change in boundary_changes:
            self.logger.info("Node normalization: %s", change)
        if not self._refine_nodes:
            if isinstance(nodes, dict) and nodes.get("array_response") is True:
                nodes["nodes"] = [
                    {**node, "id": f"n{index}"} if isinstance(node, dict) else node
                    for index, node in enumerate(nodes["nodes"], 1)
                ]
            nodes, changes = remove_duplicate_nodes(nodes)
            for change in changes:
                self.logger.info("Node normalization: %s", change)
            return nodes
        nodes, changes = stabilize_nodes(nodes)
        for change in changes:
            self.logger.info("Node normalization: %s", change)
        cleaned = nodes
        if not self._include_reasoning and isinstance(cleaned, dict) and isinstance(cleaned.get("nodes"), list):
            cleaned["nodes"] = [
                {key: value for key, value in node.items() if key != "reasoning"}
                if isinstance(node, dict) else node
                for node in cleaned["nodes"]
            ]
        return cleaned

    def _keep_usable_nodes(self, nodes: object) -> object:
        nodes, discarded = usable_nodes(nodes, include_reasoning=self._include_reasoning)
        self.partial_result |= bool(discarded)
        for change in discarded:
            self.logger.warning("Node normalization: %s", change)
        return nodes

    def _extract_validated_nodes(self, description: str, repair_limit: int) -> object:
        self.report_stage("Extracting nodes")
        extracted = self._prepare_nodes(self._extract_nodes(description), description)

        def repair_state(nodes: object, findings: list[ValidationFinding]) -> tuple:
            return tuple(findings), json.dumps(nodes, sort_keys=True, ensure_ascii=False, default=str)

        nodes = self._validate_and_repair(
            "nodes", extracted, repair_limit,
            validate=lambda nodes: self._validate_nodes(nodes, description),
            repair=lambda nodes, findings: self._prepare_nodes(self._repair_nodes(nodes, description, findings), description),
            usable=lambda value: _has_usable_nodes(value, self._include_reasoning),
            repair_state=repair_state,
        )
        return self._keep_usable_nodes(nodes) if self._refine_nodes else nodes

    def _prepare_edges(
        self, edges: object, edge_ids: Iterator[int],
    ) -> object:
        identified = assign_edge_ids(edges, edge_ids)
        return remove_duplicate_edges(identified, lambda message: self.logger.info("Edge normalization: %s", message))

    def _extract_validated_edges(self, description: str, nodes: object, repair_limit: int) -> object:
        edge_ids = count(1)
        parallel_reviewed = False

        def prepare_edges(edges: object) -> object:
            return self._prepare_edges(edges, edge_ids)

        def repair_edges(edges: object, findings: list[ValidationFinding]) -> object:
            nonlocal parallel_reviewed
            isolated = {node_id for finding in findings if finding.rule == "isolated_parallel_node"
                        for node_id in finding.subjects}
            review_available = self._refine_nodes and self.refinement_counts["nodes"] < repair_limit
            if isolated and not parallel_reviewed and review_available:
                parallel_reviewed = True
                self._review_isolated_parallel_nodes(nodes, edges, description, isolated)
                findings = self._validate_edges(edges, nodes, description)
                if not findings:
                    return edges
            corrected = self._repair_edges(edges, nodes, description, findings, edge_ids)
            return prepare_edges(corrected) if corrected is not None else None

        def repair_state(edges: object, findings: list[ValidationFinding]) -> tuple:
            _, neighbors = edge_context(edges, nodes, findings)
            structure = {(repr(edge.get("source")), repr(edge.get("target")), repr(edge.get("guard")))
                         for edge in neighbors.values()}
            return tuple(findings), frozenset(structure)

        self.report_stage("Extracting edges")
        extracted = prepare_edges(assign_edge_ids(self._extract_edges(description, nodes), edge_ids, fresh=True))
        return self._validate_and_repair(
            "edges", extracted, repair_limit,
            validate=lambda edges: self._validate_edges(edges, nodes, description),
            repair=repair_edges,
            usable=_has_edge_list,
            repair_state=repair_state,
        )

    def _validate_and_repair(
        self,
        stage: str,
        value: _Artifact,
        repair_limit: int,
        *,
        validate: Callable[[_Artifact], list[ValidationFinding]],
        repair: Callable[[_Artifact, list[ValidationFinding]], _Artifact | None],
        usable: Callable[[_Artifact], bool],
        counter: str | None = None,
        repair_state: Callable[[_Artifact, list[ValidationFinding]], tuple] | None = None,
    ) -> _Artifact:
        total_attempts = repair_limit + 1
        seen_states = set()
        best, best_rank = value, (True, float("inf"))
        for attempt in range(1, total_attempts + 1):
            self.report_stage(f"Validating {stage} (attempt {attempt}/{total_attempts})")
            findings = validate(value)
            if not findings:
                return value
            rank = (not usable(value), sum(len(finding.subjects) or 1 for finding in findings))
            if rank < best_rank:
                best, best_rank = value, rank
            self.validation_findings.extend(findings)
            for finding in findings:
                self.logger.warning("Validation %s at %s: %s", finding.rule, finding.path, finding.message)
            if repair_state is not None:
                state = repair_state(value, findings)
                if state in seen_states:
                    self.logger.warning("Stopping %s refinement after repeated findings and graph structure", stage)
                    break
                seen_states.add(state)
            if attempt <= repair_limit:
                self.report_stage(f"Repairing {stage} ({attempt}/{repair_limit})")
                self.refinement_counts[counter or stage] += 1
                corrected = repair(value, findings)
                if corrected is None and stage == "edges":
                    # No admissible candidates, so no refinement call was made.
                    self.refinement_counts[counter or stage] -= 1
                    break
                value = corrected
        self.partial_result = True
        self.logger.warning("Proceeding with %s after %s attempts", stage, attempt)
        if best != value:
            self.logger.warning("Restored best %s draft", stage)
        return best

    def _generate_json(self, template_name: str, stage: str, *, inventory: dict | None = None, **parameters: object) -> object:
        if inventory is not None:
            output_format = edge_extraction_format(inventory, include_reasoning=self._include_reasoning)
            parameters["nodes"] = self._nodes_for_edge_prompt(inventory)
        else:
            output_format = node_extraction_format(include_reasoning=self._include_reasoning)
        payload, generated = self._request_json(template_name, output_format, **parameters)
        extraction = normalize_extraction(payload, stage)
        if self.debug_trace is not None:
            self.debug_trace.extraction(stage, extraction, generated, nodes=inventory)
        if inventory is not None:
            extraction, changes = complete_boundary_edges(inventory, extraction)
            for change in changes:
                self.logger.info("Edge normalization: %s", change)
        return extraction

    def _request_json(self, template_name: str, output_format: bool | dict = True, **parameters: object) -> tuple[object, str]:
        prompt = self.render_prompt(self.prompt_name(template_name), **parameters)
        generated = self._generate(prompt, json_output=output_format)
        try:
            payload = json.loads(generated)
        except json.JSONDecodeError:
            payload = generated
        return payload, generated

    def _extract_nodes(self, description: str) -> object:
        return self._generate_json("ours_extract_nodes", "nodes", description=description)

    @staticmethod
    def _numbered_sentences(description: str) -> str:
        # shortcut: punctuation-based sentence boundaries, use a tokenizer if abbreviations matter.
        sentences = split(r"(?<=[.!?])\s+", description.strip())
        return "\n".join(f"{index}. {sentence}" for index, sentence in enumerate(sentences, 1))

    def _extract_edges(self, description: str, nodes: object) -> object:
        return self._generate_json(
            "ours_extract_edges", "edges",
            inventory=nodes,
            description=self._numbered_sentences(description),
        )

    def _validate_nodes(self, nodes: object, description: str) -> list[ValidationFinding]:
        return extraction_schema(nodes, "nodes", include_reasoning=self._include_reasoning) + list(validate_nodes(nodes, description))

    def _repair_nodes(self, nodes: object, description: str, findings: list[ValidationFinding]) -> object:
        response, raw = self._request_json(
            "ours_correct_nodes", _node_repair_format(self._include_reasoning),
            description=description,
            nodes=json.dumps(nodes, ensure_ascii=False),
            findings=json.dumps([asdict(finding) for finding in findings], ensure_ascii=False),
        )
        corrected = normalize_extraction(response, "nodes")
        if self.debug_trace is not None:
            self.debug_trace.extraction("nodes", corrected, raw)
        return corrected

    def _review_isolated_parallel_nodes(self, nodes: dict, edges: object, description: str, isolated: set[str]) -> None:
        self.report_stage("Reviewing disconnected parallel nodes")
        self.refinement_counts["nodes"] += 1
        response, raw = self._request_json(
            "ours_review_parallel_nodes", PARALLEL_NODE_REVIEW_FORMAT, description=description,
            nodes=self._nodes_for_edge_prompt(nodes), isolated=json.dumps(sorted(isolated)),
        )
        proposals = response.get("remove") if isinstance(response, dict) else None
        removed = set()
        if isinstance(proposals, list):
            for proposal in proposals:
                if not isinstance(proposal, dict):
                    continue
                node_id = proposal.get("id")
                if isinstance(node_id, str) and node_id in isolated:
                    removed.add(node_id)
        if removed:
            remaining = [node for node in nodes["nodes"] if node["id"] not in removed]

            def imbalance(records):
                counts = Counter(node.get("type") for node in records)
                return abs(counts["fork"] - counts["join"])

            if imbalance(remaining) > imbalance(nodes["nodes"]):
                self.logger.info("Kept parallel markers because removing %s would orphan a partner", sorted(removed))
                removed.clear()
            else:
                nodes["nodes"] = remaining
                self.logger.info("Removed unsupported parallel nodes %s after source review", sorted(removed))
        self.logger.info("Parallel node review kept %s for edge repair", sorted(isolated - removed))
        if self.debug_trace is not None:
            self.debug_trace.extraction("edges", edges, raw, nodes=nodes)

    def _validate_edges(self, edges: object, nodes: object, description: str) -> list[ValidationFinding]:
        return extraction_schema(edges, "edges", include_reasoning=self._include_reasoning) + list(validate_edges(edges, nodes, description))

    def _select_connection(
        self, description: str, nodes: dict, edges: dict, finding: ValidationFinding, context: dict,
        edge_ids: Iterator[int],
    ) -> dict | None:
        candidates = connectivity_candidates(nodes, edges, description)
        if not candidates:
            self.logger.info("Edge repair: no complete, structured connectivity repair available")
            return None

        selection, raw = self._request_json(
            "ours_select_connection",
            {"type": "object", "required": ["candidate_id"], "additionalProperties": False,
             "properties": {"candidate_id": {"enum": [*candidates, "none"]}}},
            **context, finding=finding.message,
            candidates="\n".join(f"{key}: {choice.change}" for key, choice in candidates.items()),
        )
        chosen = selection.get("candidate_id") if isinstance(selection, dict) else None
        if isinstance(chosen, str) and chosen in candidates:
            self.logger.info("Edge repair: selected %s: %s", chosen, candidates[chosen].change)
            edges = assign_edge_ids(candidates[chosen].edges, edge_ids)
        else:
            self.logger.info("Edge repair: no connectivity candidate selected (%r)", chosen)
        if self.debug_trace is not None:
            self.debug_trace.extraction("edges", edges, raw, nodes=nodes)
        return edges

    def _propose_edge_edits(
        self, edges: dict, findings: list[ValidationFinding], affected: set[str], neighbors: dict,
        nodes: dict, context: dict,
    ) -> tuple[object, str]:
        problems = edge_finding_ids(edges, [asdict(finding) for finding in findings])
        return self._request_json(
            "ours_edit_edges", edge_edit_format(nodes, neighbors), **context,
            affected=json.dumps(sorted(affected), ensure_ascii=False),
            findings="\n".join(f"- {item['rule']} {item.get('edge_id', '')} {item['message']}" for item in problems),
        )

    def _repair_edges(
        self, edges: object, nodes: object, description: str, findings: list[ValidationFinding], edge_ids: Iterator[int]
    ) -> object:
        if isinstance(edges, dict) and isinstance(edges.get("sentences"), list) and all(
            isinstance(sentence, dict) and isinstance(sentence.get("edges"), list)
            and all(isinstance(edge, dict) for edge in sentence["edges"])
            for sentence in edges["sentences"]
        ):
            # Fix malformed branches first. Only the candidate selector handles
            # connectivity once the other structural findings have been resolved.
            local = [finding for finding in findings if finding.rule != "edge_connectivity"]
            affected, neighbors = edge_context(edges, nodes, findings)
            context = {
                "description": relevant_sentences(description, nodes, affected, neighbors),
                "nodes": self._nodes_for_edge_prompt(nodes),
                "edges": json.dumps({
                    key: [edge.get("source"), edge.get("target"), edge.get("guard")]
                    for key, edge in neighbors.items()
                }, ensure_ascii=False),
            }
            if not local:
                return self._select_connection(description, nodes, edges, findings[0], context, edge_ids)
            response, raw = self._propose_edge_edits(edges, local, affected, neighbors, nodes, context)

            def finding_keys(draft, findings):
                by_id = edge_finding_ids(draft, [asdict(finding) for finding in findings])
                return Counter(
                    (finding["rule"], finding.get("edge_id", finding.get("path")), subject)
                    for finding in by_id
                    for subject in finding["subjects"] or (None,)
                )

            def reject_regression(before, candidate, current_nodes, candidate_nodes):
                assign_edge_ids(candidate, edge_ids)
                previous = finding_keys(before, self._validate_edges(before, current_nodes, description))
                current = finding_keys(candidate, self._validate_edges(candidate, candidate_nodes, description))
                if candidate_nodes != current_nodes:
                    def node_problems(payload):
                        interior, _ = discard_model_boundaries(payload)
                        return Counter((f.rule, f.path) for f in self._validate_nodes(interior, description))

                    old_nodes = node_problems(current_nodes)
                    new_nodes = node_problems(candidate_nodes)
                    if added := new_nodes - old_nodes:
                        return "introduced node findings " + ", ".join(f"{rule} at {path}" for rule, path in added)
                if added := current - previous:
                    return "introduced findings " + ", ".join(
                        f"{rule} at {location}" + (f" ({subject})" if subject else "")
                        for rule, location, subject in added
                    )
                if not any(rule != "edge_connectivity" for rule, _, _ in previous - current):
                    return "did not resolve a local finding"
                return None

            corrected = apply_edge_edits(
                edges, response, affected, neighbors, nodes, reject=reject_regression,
                report=lambda message: self.logger.info("Edge repair: %s", message),
            )
            if self.debug_trace is not None:
                self.debug_trace.extraction("edges", corrected, raw, nodes=nodes)
            return corrected
        self.logger.info("Edge repair: requesting a replacement for malformed extraction")
        recovered = self._generate_json(
            "ours_correct_edges", "edges",
            description=self._numbered_sentences(description),
            inventory=nodes,
            edges=json.dumps(edges, ensure_ascii=False),
            findings=json.dumps([asdict(finding) for finding in findings], ensure_ascii=False),
        )
        return assign_edge_ids(recovered, edge_ids, fresh=True)

    @staticmethod
    def _nodes_for_edge_prompt(nodes: object) -> str:
        if isinstance(nodes, dict) and isinstance(nodes.get("nodes"), list):
            fields = {"id", "type", "label"}
            filtered = [
                {key: value for key, value in node.items() if key in fields} if isinstance(node, dict) else node
                for node in nodes["nodes"]
            ]
            if nodes.get("array_response") is True:
                for node in filtered:
                    if isinstance(node, dict):
                        if node.get("type") == "action":
                            node["type"] = "activity"
                nodes = filtered
            else:
                nodes = {"nodes": filtered}
        return json.dumps(nodes, ensure_ascii=False)


class WithoutNodeRefinement(OurPipeline):
    """Evaluate node extraction without validation or correction."""

    _refine_nodes = False

    def _validate_nodes(self, nodes: object, description: str) -> list[ValidationFinding]:
        return []


class WithoutEdgeRefinement(OurPipeline):
    """Evaluate edge extraction without validation or correction."""

    def _extract_validated_edges(self, description: str, nodes: object, repair_limit: int) -> object:
        self.report_stage("Extracting edges")
        return self._extract_edges(description, nodes)


class WithoutReasoning(OurPipeline):
    """Run the separate extraction pipeline without reasoning fields in model output."""

    _include_reasoning = False

    def prompt_name(self, name: str) -> str:
        if name in {"ours_extract_nodes", "ours_extract_edges", "ours_correct_nodes", "ours_correct_edges"}:
            return name.replace("ours_", "ours_no_reasoning_", 1)
        return name
