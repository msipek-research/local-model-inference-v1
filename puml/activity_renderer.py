from .ast import (
    Action, ActivityDiagram, ActivityNode, ActivityNote, Arrow, Break, Connector, End,
    ForkBlock, Goto, IfBlock, Label, RepeatLoop, SkinParam, Start, Stop, SwitchBlock,
    Termination, WhileLoop,
)


class ActivityUmlRenderer:
    def __init__(self, indent_str: str = "  ") -> None:
        self.indent_str = indent_str
        self._lines: list[str] = []
        self._level: int = 0

    def render(self, diagram: ActivityDiagram) -> str:
        """Render a diagram as PlantUML activity source."""
        self._lines = ["@startuml"]
        self._level = 1

        if diagram.title:
            self._emit(f"title {self._escape_inline(diagram.title)}")

        for node in diagram.body:
            self._visit(node)

        self._level = 0
        self._lines.append("@enduml")
        return "\n".join(self._lines)

    def _emit(self, text: str) -> None:
        self._lines.append(f"{self.indent_str * self._level}{text}")

    @staticmethod
    def _escape_inline(text: str) -> str:
        return text.replace("\r\n", "\n").replace("\n", "\\n")

    def _visit(self, node: ActivityNode) -> None:
        if isinstance(node, Start):
            self._emit("start")
        elif isinstance(node, Stop):
            self._emit("stop")
        elif isinstance(node, End):
            self._emit("end")
        elif isinstance(node, Break):
            self._emit("break")
        elif isinstance(node, Termination):
            self._emit(node.keyword)
        elif isinstance(node, Action):
            self._emit(self._format_action(node))
        elif isinstance(node, IfBlock):
            self._visit_if(node)
        elif isinstance(node, SwitchBlock):
            self._visit_switch(node)
        elif isinstance(node, WhileLoop):
            self._visit_while(node)
        elif isinstance(node, RepeatLoop):
            self._visit_repeat(node)
        elif isinstance(node, ForkBlock):
            self._visit_fork(node)
        elif isinstance(node, Arrow):
            self._visit_arrow(node)
        elif isinstance(node, ActivityNote):
            self._visit_note(node)
        elif isinstance(node, Label):
            self._emit(f"label {node.name}")
        elif isinstance(node, Goto):
            self._emit(f"goto {node.name}")
        elif isinstance(node, Connector):
            self._emit(f"({node.name})")
        elif isinstance(node, SkinParam):
            self._emit(f"skinparam {node.setting}")
        else:
            raise TypeError(f"Unsupported ActivityNode: {type(node).__name__}")

    def _format_action(self, node: Action) -> str:
        label = self._escape_inline(node.label)
        stereo = (
            f" <<{self._escape_inline(node.stereotype)}>>" if node.stereotype else ""
        )
        return f":{label};{stereo}"

    def _visit_if(self, node: IfBlock) -> None:
        cond = self._escape_inline(node.if_branch.condition)
        if_label = (
            f" ({self._escape_inline(node.if_branch.label)})"
            if node.if_branch.label
            else ""
        )
        self._emit(f"if ({cond}) then{if_label}")
        self._level += 1
        for child in node.if_branch.body:
            self._visit(child)
        self._level -= 1

        for branch in node.elseif_branches:
            b_cond = self._escape_inline(branch.condition)
            b_label = f" ({self._escape_inline(branch.label)})" if branch.label else ""
            self._emit(f"elseif ({b_cond}) then{b_label}")
            self._level += 1
            for child in branch.body:
                self._visit(child)
            self._level -= 1

        else_label = node.else_branch.label if node.else_branch else None
        self._emit(f"else ({self._escape_inline(else_label)})" if else_label else "else")
        self._level += 1
        if node.else_branch:
            for child in node.else_branch.body:
                self._visit(child)
        self._level -= 1

        self._emit("endif")

    def _visit_switch(self, node: SwitchBlock) -> None:
        self._emit(f"switch ({self._escape_inline(node.expression)})")
        for case in node.cases:
            self._emit(f"case ({self._escape_inline(case.label)})")
            self._level += 1
            for child in case.body:
                self._visit(child)
            self._level -= 1
        self._emit("endswitch")

    def _visit_while(self, node: WhileLoop) -> None:
        cond = self._escape_inline(node.condition)
        is_part = f" is ({self._escape_inline(node.is_label)})" if node.is_label else ""
        self._emit(f"while ({cond}){is_part}")
        self._level += 1
        for child in node.body:
            self._visit(child)
        if node.backward is not None:
            self._emit(f"backward{self._format_action(node.backward)}")
        self._level -= 1
        end_part = (
            f" ({self._escape_inline(node.end_while_label)})"
            if node.end_while_label
            else ""
        )
        self._emit(f"endwhile{end_part}")

    def _visit_repeat(self, node: RepeatLoop) -> None:
        initial = f" {self._format_action(node.initial_action)}" if node.initial_action is not None else ""
        self._emit(f"repeat{initial}")
        self._level += 1
        for child in node.body:
            self._visit(child)
        if node.backward is not None:
            self._emit(f"backward{self._format_action(node.backward)}")
        self._level -= 1
        until_cond = self._escape_inline(node.until_condition)
        is_part = f" is ({self._escape_inline(node.is_label)})" if node.is_label else ""
        exit_part = f" not ({self._escape_inline(node.exit_label)})" if node.exit_label else ""
        self._emit(f"repeat while ({until_cond}){is_part}{exit_part}")

    def _visit_fork(self, node: ForkBlock) -> None:
        if not node.branches:
            return
        keyword = "split" if node.mode == "end split" else "fork"
        self._emit(keyword)
        self._level += 1
        for child in node.branches[0]:
            self._visit(child)
        self._level -= 1

        for branch_body in node.branches[1:]:
            self._emit(f"{keyword} again")
            self._level += 1
            for child in branch_body:
                self._visit(child)
            self._level -= 1

        join_spec = f" {{{node.join_spec}}}" if node.join_spec is not None else ""
        self._emit(f"{node.mode}{join_spec}")

    def _visit_arrow(self, node: Arrow) -> None:
        if node.label:
            self._emit(f"{node.style} {self._escape_inline(node.label)} {node.style}")
        else:
            self._emit(node.style)

    def _visit_note(self, node: ActivityNote) -> None:
        text = self._escape_inline(node.text)
        self._emit(f"note {node.side}: {text}")
