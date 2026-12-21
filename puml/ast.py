from __future__ import annotations
from dataclasses import dataclass, field


class ActivityNode:
    """Base marker for PlantUML activity diagram AST nodes."""


@dataclass(frozen=True)
class Start(ActivityNode):
    pass


@dataclass(frozen=True)
class Stop(ActivityNode):
    pass


@dataclass(frozen=True)
class End(ActivityNode):
    pass


@dataclass(frozen=True)
class Break(ActivityNode):
    pass


@dataclass(frozen=True)
class Termination(ActivityNode):
    keyword: str


@dataclass(frozen=True)
class Action(ActivityNode):
    label: str
    stereotype: str | None = None  # e.g. "task", "call"


@dataclass(frozen=True)
class Branch(ActivityNode):
    condition: str
    body: tuple[ActivityNode, ...]
    label: str | None = None  # e.g. "yes"


@dataclass(frozen=True)
class IfBlock(ActivityNode):
    if_branch: Branch
    elseif_branches: tuple[Branch, ...] = ()
    else_branch: Branch | None = (
        None  # condition is typically ignored when rendering "else"
    )


@dataclass(frozen=True)
class SwitchCase:
    label: str
    body: tuple[ActivityNode, ...]


@dataclass(frozen=True)
class SwitchBlock(ActivityNode):
    expression: str
    cases: tuple[SwitchCase, ...]


@dataclass(frozen=True)
class WhileLoop(ActivityNode):
    condition: str
    body: tuple[ActivityNode, ...]
    is_label: str | None = None  # e.g. "yes"
    end_while_label: str | None = None  # e.g. "no"
    backward: Action | None = None


@dataclass(frozen=True)
class RepeatLoop(ActivityNode):
    body: tuple[ActivityNode, ...]
    until_condition: str
    is_label: str | None = None
    exit_label: str | None = None
    initial_action: Action | None = None
    backward: Action | None = None


@dataclass(frozen=True)
class ForkBlock(ActivityNode):
    branches: tuple[tuple[ActivityNode, ...], ...]
    mode: str = "end fork"  # "end fork", "end merge", or "end split"
    join_spec: str | None = None


@dataclass(frozen=True)
class Label(ActivityNode):
    name: str


@dataclass(frozen=True)
class Goto(ActivityNode):
    name: str


@dataclass(frozen=True)
class Connector(ActivityNode):
    name: str


@dataclass(frozen=True)
class Arrow(ActivityNode):
    label: str | None = None
    style: str = "->"  # e.g. "->", "-down->", "-right->", "-->"


@dataclass(frozen=True)
class ActivityNote(ActivityNode):
    text: str
    side: str = "right"  # "left" or "right"


@dataclass(frozen=True)
class SkinParam(ActivityNode):
    setting: str


@dataclass(frozen=True)
class ActivityDiagram(ActivityNode):
    title: str | None = None
    body: tuple[ActivityNode, ...] = field(default_factory=tuple)

