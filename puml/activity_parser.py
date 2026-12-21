"""Parse the line-oriented PlantUML activity syntax used by this project."""

import re

from .ast import (
    Action, ActivityDiagram, ActivityNode, ActivityNote, Arrow, Branch, Break, Connector, End,
    ForkBlock, Goto, IfBlock, Label, RepeatLoop, SkinParam, Start, Stop, SwitchBlock, SwitchCase,
    Termination, WhileLoop,
)


# Conditionals follow PlantUML's own command grammar (CommandIf2, CommandElseIf2/3,
# CommandElse3, CommandEndif3 in PlantUML 1.2026.1), which is more lenient than its
# documentation: "then" is optional, "else if" and "end if" may be spaced, and each
# statement may end with a semicolon. As in PlantUML, a condition extends to the last
# parenthesis that still lets the rest of the line match.
_IF = r"if\s*\((.*?)\)\s*(?:then(?:\s*\((.*)\))?)?\s*;?"
_ELSEIF = r"else\s*if\s*\((.*?)\)\s*(?:then(?:\s*\((.*)\))?)?\s*;?"
_ELSE = r"else(?:\s*\((.*)\))?\s*;?"
_ENDIF = r"end\s*if\s*;?"
# Accept the spaced spelling sometimes emitted by the baseline model.
_ENDWHILE = r"end\s*while(?:\s*\((.*)\))?"
_ENDREPEAT = r"repeat\s*while\s*\((.*?)\)(?:\s*is\s*\((.*?)\))?(?:\s*not\s*\((.*)\))?"
_BACKWARD = r"backward\s*"
_END_FORK = r"end\s*(fork|merge)(?:\s*\{([^{}]+)\})?"
_CASE = r"case\s*\((.*)\)"
_ACTION = r":((?:\\.|[^\\])*);(?:\s*<<(.*)>>)?"
_ARROW = r"(-(?:\[[^\]]+\]|[\w-])*>)\s*(?:(.*?)\s*(?:\1|;))?"
_MARKERS = {"start": Start, "stop": Stop, "end": End}
# PlantUML accepts an optional semicolon after these markers (CommandStart3, CommandStop3, CommandEnd3).
_MARKER = r"(start|stop|end)\s*;?"


def _unescape(text: str | None) -> str | None:
    return text.replace(r"\n", "\n") if text is not None else None


class ActivityUmlParser:
    def parse(self, source: str) -> ActivityDiagram:
        """Parse one diagram, raising ValueError for unsupported or incomplete syntax."""
        return _DiagramParser(source).parse()


class _DiagramParser:
    def __init__(self, source: str) -> None:
        # Structural statements are line-oriented. Text blocks consume their own continuation lines.
        self.lines = [
            (number, line.strip())
            for number, line in enumerate(source.splitlines(), start=1)
            if not line.lstrip().startswith("'")
        ]
        self.index = 0
        self.loop_depth = 0

    def parse(self) -> ActivityDiagram:
        self._expect(r"@startuml")
        title = self._take(r"title\s+(.+)")
        body = self._body(r"@enduml")
        self._expect(r"@enduml")
        if self._peek():
            raise self._error("Unexpected content after @enduml")
        return ActivityDiagram(_unescape(title[1]) if title else None, body)

    def _peek(self) -> str:
        while self.index < len(self.lines) and not self.lines[self.index][1]:
            self.index += 1
        return self.lines[self.index][1] if self.index < len(self.lines) else ""

    def _take(self, pattern: str) -> re.Match[str] | None:
        match = re.fullmatch(pattern, self._peek())
        if match:
            self.index += 1
        return match

    def _expect(self, pattern: str, name: str | None = None) -> re.Match[str]:
        match = self._take(pattern)
        if match is None:
            raise self._error(f"Expected {name or pattern.split('(')[0].rstrip()}")
        return match

    def _error(self, message: str) -> ValueError:
        if self.index == len(self.lines):
            return ValueError(f"End of input: {message}")
        number, line = self.lines[self.index]
        return ValueError(f"Line {number}: {message}: {line}")

    def _body(self, *terminators: str) -> tuple[ActivityNode, ...]:
        nodes = []
        while (line := self._peek()) and not any(
            re.fullmatch(pattern, line) for pattern in terminators
        ):
            nodes.append(self._node())
        return tuple(nodes)

    def _node(self) -> ActivityNode:
        if re.fullmatch(r"break(?:\s*;)?", self._peek()):
            if not self.loop_depth:
                raise self._error("break requires an enclosing loop")
            self.index += 1
            return Break()
        if re.fullmatch(_ENDWHILE, self._peek()):
            raise self._error("Unexpected endwhile. Close any nested blocks before ending a while loop")
        if match := self._take(_MARKER):
            return _MARKERS[match[1]]()
        if self._peek().startswith(":"):
            return self._action()
        if match := self._take(_IF):
            return self._if_block(match)
        if match := self._take(r"switch\s*\((.*)\)"):
            return self._switch(match[1])
        if match := self._take(r"while\s*\((.*?)\)(?:\s*is\s*\((.*)\))?"):
            body, backward, end = self._loop_body(_ENDWHILE)
            return WhileLoop(_unescape(match[1]), body, _unescape(match[2]), _unescape(end[1]), backward)
        if self._take(r"repeat"):
            return self._repeat()
        if re.match(r"repeat\s*:", self._peek()):
            return self._repeat(self._action(r"repeat\s*"))
        if self._take(r"fork"):
            return self._parallel(r"fork\s*again", _END_FORK)
        if self._take(r"split"):
            return self._parallel(r"split\s*again", r"end\s*(split)")
        if match := self._take(r"(kill|detach)(?:\s*;)?"):
            return Termination(match[1])
        if match := self._take(r"label\s+(\S+)"):
            return Label(match[1])
        if match := self._take(r"goto\s+(\S+)"):
            return Goto(match[1])
        if match := self._take(r"\(([^()]+)\)"):
            return Connector(match[1].strip())
        if match := self._take(_ARROW):
            return Arrow(_unescape(match[2]) or None, match[1])
        if match := self._take(r"note\s+(left|right)\s*:\s*(.*)"):
            return ActivityNote(match[2].replace(r"\n", "\n"), match[1])
        if match := self._take(r"note\s+(left|right)"):
            return self._block_note(match[1])
        if match := self._take(r"skinparam\s+([\w.]+\s+[^{}]+)"):
            return SkinParam(match[1])
        raise self._error("Unsupported activity statement")

    def _action(self, prefix: str = "") -> Action:
        lines = []
        for index in range(self.index, len(self.lines)):
            _, line = self.lines[index]
            if line in ("@startuml", "@enduml"):
                break
            lines.append(line)
            if ";" not in line:
                continue
            if match := re.fullmatch(prefix + _ACTION, "\n".join(lines)):
                self.index = index + 1
                label = match[1].replace(r"\;", ";")
                return Action(_unescape(label), _unescape(match[2]))
        raise self._error("Unsupported activity statement")

    def _loop_body(
        self, closer: str,
    ) -> tuple[tuple[ActivityNode, ...], Action | None, re.Match[str]]:
        self.loop_depth += 1
        try:
            backward_pattern = _BACKWARD + r":.*"
            body = self._body(closer, backward_pattern)
            backward = self._action(_BACKWARD) if re.fullmatch(backward_pattern, self._peek()) else None
            return body, backward, self._expect(closer)
        finally:
            self.loop_depth -= 1

    def _repeat(self, initial_action: Action | None = None) -> RepeatLoop:
        body, backward, end = self._loop_body(_ENDREPEAT)
        return RepeatLoop(body, _unescape(end[1]), _unescape(end[2]), _unescape(end[3]), initial_action, backward)

    def _parallel(self, next_branch: str, closer: str) -> ForkBlock:
        branches = [self._body(next_branch, closer)]
        while self._take(next_branch):
            branches.append(self._body(next_branch, closer))
        end = self._expect(closer)
        join_spec = end[2].strip() if end.lastindex == 2 else None
        if join_spec is not None and end[1] != "fork":
            raise self._error("A join specification requires end fork")
        return ForkBlock(tuple(branches), f"end {end[1]}", join_spec)

    def _switch(self, expression: str) -> SwitchBlock:
        cases = []
        case = self._expect(_CASE)
        while case:
            cases.append(SwitchCase(_unescape(case[1]), self._body(_CASE, r"endswitch")))
            case = self._take(_CASE)
        self._expect(r"endswitch")
        return SwitchBlock(_unescape(expression), tuple(cases))

    def _block_note(self, side: str) -> ActivityNote:
        lines = []
        while self.index < len(self.lines):
            _, line = self.lines[self.index]
            if line == "@enduml":
                break
            self.index += 1
            if re.fullmatch(r"end\s*note", line):
                return ActivityNote(_unescape("\n".join(lines)), side)
            lines.append(line)
        raise self._error("Expected end note")

    def _if_block(self, header: re.Match[str]) -> IfBlock:
        # PlantUML also closes outstanding conditionals at the diagram boundary.
        # Leave @enduml for the outer parser, including when several ifs are open.
        terminators = (_ELSEIF, _ELSE, _ENDIF, r"@enduml")
        first = Branch(header[1].replace(r"\n", "\n"), self._body(*terminators), _unescape(header[2]))
        alternatives = []
        while match := self._take(_ELSEIF):
            alternatives.append(
                Branch(match[1].replace(r"\n", "\n"), self._body(*terminators), _unescape(match[2]))
            )
        fallback = None
        if match := self._take(_ELSE):
            fallback = Branch("", self._body(_ENDIF, r"@enduml"), _unescape(match[1]))
        if self._peek() != "@enduml":
            self._expect(_ENDIF, "endif")
        return IfBlock(first, tuple(alternatives), fallback)
