"""Convert a PlantUML activity AST to a directed control-flow graph."""

from itertools import count

import networkx as nx

from .ast import (
    Action, ActivityDiagram, ActivityNode, ActivityNote, Arrow, Break, Connector, End, ForkBlock,
    Goto, IfBlock, Label, RepeatLoop, SkinParam, Start, Stop, SwitchBlock, Termination, WhileLoop,
)


# A continuation identifies the next node and the label on the way to it.
_Continuation = tuple[int, str | None] | None


def puml_to_digraph(diagram: ActivityDiagram) -> nx.DiGraph:
    """Use the dataset's ``type`` and ``label`` attributes for control flow."""
    builder = _GraphBuilder()
    entry = builder.sequence(diagram.body, None)
    entry = builder.resolve_control_targets(entry)
    if builder.prune_unreachable:
        # Reverse traversal can create a suffix before discovering that all paths skip it.
        reachable = {entry[0]} | nx.descendants(builder.graph, entry[0]) if entry else set()
        builder.graph.remove_nodes_from(set(builder.graph) - reachable)
    return builder.graph


class _GraphBuilder:
    def __init__(self) -> None:
        self.graph = nx.DiGraph()
        self.ids = count()
        self.prune_unreachable = False
        self.detached_ends: set[int] = set()
        self.control_markers: dict[tuple[str, str], int] = {}
        self.control_targets: dict[int, _Continuation] = {}
        self.connector_exits: dict[int, _Continuation] = {}

    def node(self, kind: str, label: str | None = None) -> int:
        node_id = next(self.ids)
        self.graph.add_node(node_id, type=kind)
        if label is not None:
            self.graph.nodes[node_id]["label"] = label
        return node_id

    def connect(self, source: int, continuation: _Continuation, label: str | None = None) -> None:
        if continuation is None:
            return
        target, arrow_label = continuation
        label = arrow_label if label is None else label
        self.graph.add_edge(source, target)
        if label is not None:
            attrs = self.graph.edges[source, target]
            existing = attrs.get("label")
            # A DiGraph has one edge when two empty branches share a destination.
            attrs["label"] = f"{existing} | {label}" if existing and existing != label else label

    def sequence(
        self, body: tuple[ActivityNode, ...], following: _Continuation, *, loop_exit: _Continuation = None,
    ) -> _Continuation:
        for node in reversed(body):
            match node:
                case ActivityNote() | SkinParam():
                    continue
                case Arrow(label=label):
                    if following is not None and label is not None:
                        following = (following[0], label)
                    continue
                case Break():
                    self.prune_unreachable = True
                    following = loop_exit
                    continue
                case Goto(name=name):
                    self.prune_unreachable = True
                    following = (self.control_marker("label", name), None)
                    continue
                case Label(name=name):
                    self.define_control_target("label", name, following)
                    continue
                case Connector(name=name):
                    marker = self.control_marker("connector", name)
                    if following is not None and following[0] in self.detached_ends:
                        self.connector_exits.setdefault(marker, following)
                    else:
                        self.define_control_target("connector", name, following)
                    following = (marker, None)
                    continue
                case Start():
                    entry = self.node("start")
                    self.connect(entry, following)
                case Stop() | End():
                    entry = self.node("stop" if isinstance(node, Stop) else "end")
                case Termination(keyword=keyword):
                    self.prune_unreachable = True
                    entry = self.node("end")
                    if keyword == "detach":
                        self.detached_ends.add(entry)
                case Action(label=label):
                    entry = self.node("action", label)
                    self.connect(entry, following)
                case IfBlock():
                    entry = self.decision(node, following, loop_exit)
                case SwitchBlock():
                    entry = self.switch(node, following, loop_exit)
                case ForkBlock(branches=()):
                    continue
                case ForkBlock():
                    entry = self.fork(node, following, loop_exit)
                case WhileLoop():
                    entry = self.while_loop(node, following)
                case RepeatLoop():
                    following = self.repeat_loop(node, following)
                    continue
                case _:
                    raise TypeError(f"Unsupported activity node: {type(node).__name__}")
            following = (entry, None)
        return following

    def while_loop(self, loop: WhileLoop, following: _Continuation) -> int:
        decision = self.node("decision", loop.condition)
        loop_back = self.prepend_action(loop.backward, (decision, None))
        self.connect(decision, self.sequence(loop.body, loop_back, loop_exit=following), loop.is_label)
        self.connect(decision, following, loop.end_while_label)
        return decision

    def repeat_loop(self, loop: RepeatLoop, following: _Continuation) -> _Continuation:
        decision = self.node("decision", loop.until_condition)
        body = self.sequence(loop.body, (decision, None), loop_exit=following)
        entry = self.prepend_action(loop.initial_action, body)
        self.connect(decision, self.prepend_action(loop.backward, entry), loop.is_label)
        self.connect(decision, following, loop.exit_label)
        return entry

    def prepend_action(self, action: Action | None, following: _Continuation) -> _Continuation:
        if action is None:
            return following
        entry = self.node("action", action.label)
        self.connect(entry, following)
        return entry, None

    def decision(self, block: IfBlock, following: _Continuation, loop_exit: _Continuation) -> int:
        merge = self.node("merge")
        self.connect(merge, following)
        fallback = block.else_branch
        no_path = self.sequence(fallback.body, (merge, None), loop_exit=loop_exit) if fallback else (merge, None)
        no_label = fallback.label if fallback else None
        for branch in reversed((block.if_branch, *block.elseif_branches)):
            entry = self.node("decision", branch.condition)
            self.connect(entry, self.sequence(branch.body, (merge, None), loop_exit=loop_exit), branch.label)
            self.connect(entry, no_path, no_label)
            no_path, no_label = (entry, None), None
        if self.graph.in_degree(merge) == 0:
            self.graph.remove_node(merge)
        return entry

    def switch(self, block: SwitchBlock, following: _Continuation, loop_exit: _Continuation) -> int:
        entry = self.node("decision", block.expression)
        merge = self.node("merge")
        self.connect(merge, following)
        for case in block.cases:
            self.connect(entry, self.sequence(case.body, (merge, None), loop_exit=loop_exit), case.label)
        if self.graph.in_degree(merge) == 0:
            self.graph.remove_node(merge)
            self.prune_unreachable = True
        return entry

    def fork(self, block: ForkBlock, following: _Continuation, loop_exit: _Continuation) -> int:
        entry = self.node("fork")
        join = self.node("join" if block.mode == "end fork" else "merge")
        if block.join_spec is not None:
            self.graph.nodes[join]["join_spec"] = block.join_spec
        self.connect(join, following)
        for branch in block.branches:
            self.connect(entry, self.sequence(branch, (join, None), loop_exit=loop_exit))
        if self.graph.in_degree(join) == 0:
            self.graph.remove_node(join)
        return entry

    def control_marker(self, kind: str, name: str) -> int:
        key = kind, name
        if key not in self.control_markers:
            self.control_markers[key] = next(self.ids)
        return self.control_markers[key]

    def define_control_target(self, kind: str, name: str, continuation: _Continuation) -> None:
        marker = self.control_marker(kind, name)
        if marker in self.control_targets:
            raise ValueError(f"Multiple continuations for {kind} {name!r}")
        self.control_targets[marker] = continuation

    def resolve_control_targets(self, entry: _Continuation) -> _Continuation:
        if not self.control_markers:
            return entry
        # A detached connector without a second marker ends the path locally.
        for marker, continuation in self.connector_exits.items():
            self.control_targets.setdefault(marker, continuation)
        for (kind, name), marker in self.control_markers.items():
            if marker not in self.control_targets:
                raise ValueError(f"No continuation for {kind} {name!r}")

        # Labels and connectors route edges without adding scored activity nodes.
        original_edges = list(self.graph.edges(data=True))
        self.graph.remove_edges_from(original_edges)
        self.graph.remove_nodes_from(self.control_targets)
        for source, target, attrs in original_edges:
            if source not in self.control_targets:
                self.connect(source, self.resolve_continuation((target, attrs.get("label"))))
        return self.resolve_continuation(entry)

    def resolve_continuation(self, continuation: _Continuation) -> _Continuation:
        seen = set()
        while continuation is not None and continuation[0] in self.control_targets:
            marker, label = continuation
            if marker in seen:
                raise ValueError("Cycle of labels or connectors has no activity")
            seen.add(marker)
            continuation = self.control_targets[marker]
            if continuation is not None and label is not None:
                continuation = continuation[0], label
        return continuation
