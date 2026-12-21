"""Structure extracted control flow as a PlantUML activity AST."""

from collections.abc import Hashable

import networkx as nx

from .ast import (
    Action, ActivityDiagram, ActivityNode, ActivityNote, Branch, ForkBlock, IfBlock, RepeatLoop, Start, Stop,
    WhileLoop,
)


_EXIT = object()


def partial_digraph_to_puml(graph: nx.DiGraph) -> ActivityDiagram:
    """Keep structured regions, recording the parts that could not be represented."""
    if not graph:
        return ActivityDiagram(body=(Start(), Stop()))

    root = next((node for node, attrs in graph.nodes(data=True) if attrs["type"] == "start"), next(iter(graph)))
    paths = nx.single_source_shortest_path(graph, root)
    exits = [path for node, path in paths.items() if graph.nodes[node]["type"] == "end"]
    path = max(exits or paths.values(), key=lambda route: sum(graph.nodes[node]["type"] == "action" for node in route))
    # A trapped branch should not prevent computing joins in the rest of the graph.
    # Without a reachable end, use the same stopping point as the last-resort path.
    terminals = [route[-1] for route in exits] or [path[-1]]
    live = set(terminals)
    for terminal in terminals:
        live.update(nx.ancestors(graph, terminal))
    region = graph.subgraph(live.intersection(paths)).copy()
    if not exits:
        last = path[-1]
        region.remove_edges_from(list(region.out_edges(last)))
        boundary = object()
        region.add_node(boundary, type="end")
        region.add_edge(last, boundary)
    try:
        builder = _PartialBuilder(region)
        diagram = builder.diagram(allow_omissions=True)
        kept = builder.visited - builder.omitted_nodes
        used = set(builder.graph.subgraph(builder.visited).edges) - builder.omitted_edges
        return _with_omissions(diagram, graph, kept, used)
    except (ValueError, TypeError, AttributeError, RecursionError):
        # A malformed entry or an irreducible region can prevent even local recovery.
        pass

    actions = [Action(graph.nodes[node]["label"]) for node in path if graph.nodes[node]["type"] == "action"]
    diagram = ActivityDiagram(body=(Start(), *actions, Stop()))
    return _with_omissions(diagram, graph, set(path), set(zip(path, path[1:])))


def _with_omissions(diagram: ActivityDiagram, graph: nx.DiGraph, kept: set, used: set) -> ActivityDiagram:
    omitted = [f"{node}: {attrs.get('label') or attrs['type']}" for node, attrs in graph.nodes(data=True)
               if node not in kept and attrs["type"] not in ("start", "end")]
    other_edges = [f"{source} -> {target}" for source, target in graph.edges if (source, target) not in used]
    notes = []
    if omitted:
        notes.append("Other extracted nodes: " + ", ".join(omitted))
    if other_edges:
        notes.append("Other extracted transitions: " + ", ".join(other_edges))
    if not notes:
        return diagram
    body = list(diagram.body)
    position = -1 if isinstance(body[-1], Stop) else len(body)
    body.insert(position, ActivityNote("\n".join(notes)))
    return ActivityDiagram(body=tuple(body))


def digraph_to_puml(graph: nx.DiGraph) -> ActivityDiagram:
    """Convert a structured graph in node insertion order, inferring missing boundaries."""
    if not graph:
        return ActivityDiagram(body=(Start(), Stop()))
    return _ActivityBuilder(graph).diagram()


class _ActivityBuilder:
    def __init__(self, graph: nx.DiGraph) -> None:
        self.graph = graph.copy()
        self.order = {node: index for index, node in enumerate(graph)}
        self.visited: set[Hashable] = set()
        self.render_terminal_stops = False

        starts = [node for node, attrs in graph.nodes(data=True) if attrs.get("type") == "start"]
        ends = [node for node, attrs in graph.nodes(data=True) if attrs.get("type") == "end"]
        if starts or ends:
            root = self._set_explicit_boundaries(graph, starts, ends)
        else:
            root = self._set_inferred_boundaries(graph)

        # In the reversed graph, a decision's immediate dominator is its join.
        self.joins = nx.immediate_dominators(self.graph.reverse(copy=False), self.exit)
        self.joins[self.exit] = self.exit
        if len(self.joins) != len(self.graph):
            raise ValueError("Every activity must have a path to the end")
        self.loops = self._find_loop_back_edges(graph, root)

    def diagram(self, *, allow_omissions: bool = False) -> ActivityDiagram:
        body = self.region(self.entry, self.exit)
        if not allow_omissions and self.visited != set(self.order) - {_EXIT}:
            raise ValueError("Activity graph contains flow outside the structured diagram")
        if self.render_terminal_stops:
            return ActivityDiagram(body=(Start(), *body))
        return ActivityDiagram(body=(Start(), *body, Stop()))

    def _set_explicit_boundaries(
        self, graph: nx.DiGraph, starts: list[Hashable], ends: list[Hashable],
    ) -> Hashable:
        if len(starts) != 1 or not ends:
            raise ValueError("Expected exactly one start and at least one end in a graph with explicit boundaries")
        start = starts[0]
        if graph.in_degree(start) or graph.out_degree(start) != 1 or any(graph.out_degree(end) for end in ends):
            raise ValueError("Start must have one outgoing edge and no incoming edges; end must have no outgoing edges")
        if len(nx.descendants(graph, start)) != len(graph) - 1:
            raise ValueError("Every activity must be reachable from start")

        self.entry = next(graph.successors(start))
        self.visited.add(start)
        if len(ends) == 1:
            self.exit = ends[0]
            self.visited.add(self.exit)
        else:
            self.render_terminal_stops = True
            self._set_shared_exit(ends)
        return start

    def _set_inferred_boundaries(self, graph: nx.DiGraph) -> Hashable:
        components = list(nx.strongly_connected_components(graph))
        condensed = nx.condensation(graph, components)
        entry_components = [component for component, degree in condensed.in_degree if degree == 0]
        if len(entry_components) != 1:
            raise ValueError("Activity graph must have one entry region")
        self.entry = min(components[entry_components[0]], key=self.order.__getitem__)
        terminals = [node for node, degree in graph.out_degree if degree == 0]
        self._set_shared_exit(terminals)
        return self.entry

    def _set_shared_exit(self, terminals: list[Hashable]) -> None:
        self.exit = _EXIT
        self.order[_EXIT] = len(self.graph)
        self.graph.add_node(_EXIT)
        self.graph.add_edges_from((node, _EXIT) for node in terminals)

    def _find_loop_back_edges(self, graph: nx.DiGraph, root: Hashable) -> dict[Hashable, set[Hashable]]:
        dominators = nx.immediate_dominators(self.graph, root)
        tree = nx.DiGraph((parent, child) for child, parent in dominators.items() if child != parent)
        tree.add_node(root)
        tails_by_head: dict[Hashable, set[Hashable]] = {}
        for tail in graph:
            ancestors = nx.ancestors(tree, tail) | {tail}
            for head in graph.successors(tail):
                if head in ancestors:
                    tails_by_head.setdefault(head, set()).add(tail)
        return tails_by_head

    def guard(self, source: Hashable, target: Hashable) -> str | None:
        return self.graph.edges[source, target].get("label")

    def successors(self, node: Hashable) -> list[Hashable]:
        return sorted(self.graph.successors(node), key=self.order.__getitem__)

    def region(
        self, node: Hashable, stop: Hashable, *, skip_loop: bool = False
    ) -> tuple[ActivityNode, ...]:
        body = []
        while node != stop:
            if node == self.exit or node in self.visited:
                raise ValueError("Activity branches do not form a structured region")
            block, node = self._step(node, stop, skip_loop)
            skip_loop = False
            if block is not None:
                body.append(block)
        return tuple(body)

    def _step(
        self, node: Hashable, stop: Hashable, skip_loop: bool,
    ) -> tuple[ActivityNode | None, Hashable]:
        if node in self.loops and not skip_loop:
            return self.loop(node)
        return self._statement(node)

    def _statement(self, node: Hashable) -> tuple[ActivityNode, Hashable]:
        self.visited.add(node)
        attrs = self.graph.nodes[node]
        kind = attrs["type"]
        successors = self.successors(node)
        if kind == "action" and len(successors) == 1:
            return Action(attrs["label"]), successors[0]
        if kind == "end" and self.render_terminal_stops:
            return Stop(), self.exit
        if kind == "decision" and len(successors) >= 2:
            join = self.joins[node]
            ordered = sorted(successors, key=lambda target: self.guard_order(node, target))
            first, *middle, last = ordered
            condition = attrs["label"] if not middle else self.guard(node, first)
            return IfBlock(
                Branch(condition, self.region(first, join), self.guard(node, first)),
                elseif_branches=tuple(
                    Branch(self.guard(node, branch), self.region(branch, join), self.guard(node, branch))
                    for branch in middle
                ),
                else_branch=Branch("", self.region(last, join), self.guard(node, last)),
            ), join
        if kind == "fork" and len(successors) >= 2:
            return self._fork(node, successors)
        raise self._unsupported_node(node, successors)

    def _fork(self, node: Hashable, successors: list[Hashable]) -> tuple[ForkBlock, Hashable]:
        join = self.joins[node]
        if (
            self.graph.nodes[join].get("type") != "join"
            or self.graph.in_degree(join) < 2
            or self.graph.out_degree(join) != 1
        ):
            raise ValueError(f"Fork at {node!r} requires a matching join with one continuation")
        branches = tuple(self.region(branch, join) for branch in successors)
        if join in self.visited:
            raise ValueError(f"Join at {join!r} belongs to more than one fork")
        self.visited.add(join)
        fork = ForkBlock(branches, join_spec=self.graph.nodes[join].get("join_spec"))
        return fork, next(self.graph.successors(join))

    def _unsupported_node(self, node: Hashable, successors: list[Hashable]) -> ValueError:
        attrs = self.graph.nodes[node]
        kind = attrs["type"]
        expected = {"action": "1", "decision": "at least 2", "fork": "at least 2"}.get(kind)
        detail = (
            f"expected {expected} successor(s), found {len(successors)}"
            if expected else "expected an action, decision, or fork"
        )
        outgoing = []
        for target in successors:
            if target is _EXIT:
                outgoing.append("<implicit stop>")
            else:
                target_attrs = self.graph.nodes[target]
                outgoing.append(
                    f"{target!r} (type={target_attrs.get('type')!r}, "
                    f"label={target_attrs.get('label')!r}, guard={self.guard(node, target)!r})"
                )
        return ValueError(
            f"Cannot convert activity node {node!r} "
            f"(type={kind!r}, label={attrs.get('label')!r}): {detail}. "
            f"Outgoing transitions: {', '.join(outgoing) or 'none'}."
        )

    def guard_order(self, source: Hashable, target: Hashable) -> int:
        guard = (self.guard(source, target) or "").strip().casefold()
        if guard in ("yes", "true"):
            return -1
        if guard in ("no", "false"):
            return 1
        return 0

    def loop(self, head: Hashable) -> tuple[ActivityNode, Hashable]:
        tails = self.loops[head]
        members = {head}
        pending = list(tails - members)
        while pending:
            node = pending.pop()
            if node not in members:
                members.add(node)
                pending.extend(self.graph.predecessors(node))

        exits = [(node, target) for node in members for target in self.graph.successors(node) if target not in members]
        if len(exits) != 1:
            raise ValueError(f"Expected one exit from loop at {head!r}")
        test, following = exits[0]
        attrs = self.graph.nodes[test]
        if attrs["type"] != "decision" or self.graph.out_degree(test) != 2:
            raise ValueError(f"Expected a binary loop decision at {test!r}")
        again = next(target for target in self.graph.successors(test) if target in members)
        condition, retry, leave = attrs["label"], self.guard(test, again), self.guard(test, following)
        if test == head:
            self.visited.add(head)
            return WhileLoop(condition, self.region(again, head), retry, leave), following
        if again == head and tails == {test}:
            body = self.region(head, test, skip_loop=True)
            self.visited.add(test)
            return RepeatLoop(body, condition, retry, leave), following
        # A single action confined to the retry edge maps directly to PlantUML's
        # backward clause. It must not execute on entry or on the exit route.
        if (
            tails == {again} and self.graph.nodes[again].get("type") == "action"
            and self.graph.in_degree(again) == 1 and self.successors(again) == [head]
        ):
            body = self.region(head, test, skip_loop=True)
            self.visited.update((test, again))
            backward = Action(self.graph.nodes[again]["label"])
            return RepeatLoop(body, condition, retry, leave, backward=backward), following
        raise ValueError(f"Loop at {head!r} is neither a while loop nor a repeat loop")


class _PartialBuilder(_ActivityBuilder):
    """Recover inside the smallest failing block, leaving its siblings intact."""

    def __init__(self, graph: nx.DiGraph) -> None:
        super().__init__(graph)
        self.omitted_nodes = set()
        self.omitted_edges = set()

    def _step(
        self, node: Hashable, stop: Hashable, skip_loop: bool,
    ) -> tuple[ActivityNode | None, Hashable]:
        checkpoint = self.visited.copy(), self.omitted_nodes.copy(), self.omitted_edges.copy()
        try:
            return super()._step(node, stop, skip_loop)
        except ValueError:
            # A failed block may have consumed complete sub-branches already.
            self.visited, self.omitted_nodes, self.omitted_edges = checkpoint

        remaining = nx.subgraph_view(self.graph, filter_node=lambda n: n == stop or n not in self.visited)
        try:
            following = nx.shortest_path(remaining, node, stop)[1]
        except nx.NetworkXNoPath as error:
            raise ValueError("Cannot recover this branch independently") from error
        self.visited.add(node)
        self.omitted_edges.update((node, target) for target in self.graph[node] if target != following)
        attrs = self.graph.nodes[node]
        if attrs["type"] == "action":
            return Action(attrs["label"]), following
        self.omitted_nodes.add(node)
        return None, following
