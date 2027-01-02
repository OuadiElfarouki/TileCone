"""The translated program: DSL text and what each line came from."""

import os
import re
import secrets
import shutil
from dataclasses import dataclass
from pathlib import Path

from . import _show
from ._diagnostics import Diagnostic

#: The words the DSL refuses as a tensor name. Function names are allowed.
RESERVED = frozenset({"Tensor", "Parameter", "true", "false"})


@dataclass(frozen=True)
class Input:
    name: str
    #: "input" or "parameter".
    role: str
    #: The argument's name, or the parameter's path in the module.
    source: str
    shape: tuple[int, ...]
    dtype: str
    line: int


@dataclass(frozen=True)
class Operation:
    name: str
    function: str
    #: Tensor names by operand position, and a number as written. A tensor read twice appears twice.
    operands: tuple[str, ...]
    shape: tuple[int, ...]
    dtype: str
    line: int
    target: str
    node: str
    location: str | None


@dataclass(frozen=True)
class Group:
    """The operations of one call of a submodule."""

    #: The submodule's path, or its class when it has none, numbered from the second call on.
    name: str
    #: Names of operations, in program order.
    operations: tuple[str, ...]


@dataclass(frozen=True)
class Program:
    dsl: str
    inputs: tuple[Input, ...]
    operations: tuple[Operation, ...]
    output: str
    #: Notices only. An error raises `ExportError` instead.
    diagnostics: tuple[Diagnostic, ...]
    #: The submodules with several operations. The app may show them as operation groups.
    groups: tuple[Group, ...] = ()

    def show(self, *, browser: bool = False, height: int = 640) -> None:
        """Open the program in TileCone: below the cell in a notebook, `height` pixels high,
        and otherwise, or with `browser=True`, in the default browser."""
        self._print_left_out()
        if browser or not _show.in_notebook():
            _show.show_in_browser(self)
        else:
            _show.show_in_cell(self, height)

    def _print_left_out(self) -> None:
        """The figures leave these results out, and the DSL that says so starts out of sight."""
        for left_out in (d for d in self.diagnostics if d.code == "RESULT_LEFT_OUT"):
            print(f"Note: {left_out.message}.")

    def save(self, path) -> None:
        """Write the DSL, or for a name ending in `.html` the app with the program open in
        it. Only the page holds the groups. A failure leaves an existing file as it was."""
        path = Path(path).resolve()
        text = _show.page(self) if path.suffix.lower() == ".html" else self.dsl
        partial = path.with_name(f".{path.name}.{secrets.token_hex(4)}")
        try:
            with open(partial, "x", encoding="utf-8", newline="\n") as file:
                file.write(text)
                file.flush()
                os.fsync(file.fileno())
            if path.exists():
                shutil.copymode(path, partial)
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)


class Names:
    """Distinct DSL names. The same requests in the same order give the same names."""

    def __init__(self):
        self._used = set(RESERVED)

    def take(self, wanted: str) -> str:
        """`wanted` with other characters replaced, and a number if it is in use."""
        base = re.sub(r"[^A-Za-z0-9_]", "_", wanted)
        if not base or base[0].isdigit():
            base = "_" + base
        name, n = base, 2
        while name in self._used:
            name, n = f"{base}_{n}", n + 1
        self._used.add(name)
        return name

    def number(self, function: str) -> str:
        """`relu_1`, `relu_2`: the results of one function in order."""
        n = 1
        while f"{function}_{n}" in self._used:
            n += 1
        self._used.add(f"{function}_{n}")
        return f"{function}_{n}"


class Source:
    """DSL text under construction, one statement per line.

    A statement's comment is its clauses joined by "; ", which no clause contains, so that a
    reader of the text can find the one that records an omitted argument.
    """

    def __init__(self, comments: list[str]):
        self._lines = [f"# {c}" for c in comments]
        self._clauses: dict[int, list[str]] = {}

    def assign(self, name: str, expression: str) -> int:
        self._lines.append(f"{name} = {expression}")
        return len(self._lines)

    def comment(self, line: int, clause: str) -> None:
        if "; " in clause or "\n" in clause:
            raise ValueError(f"a comment clause cannot hold '; ' or a line break: {clause!r}")
        self._clauses.setdefault(line, []).append(clause)

    def text(self) -> str:
        return "".join(f"{text}  # {'; '.join(self._clauses[n])}\n" if n in self._clauses else f"{text}\n"
                       for n, text in enumerate(self._lines, 1))
