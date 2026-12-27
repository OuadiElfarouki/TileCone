"""The translated program: DSL text and what each line came from."""

import os
import re
import secrets
import shutil
from dataclasses import dataclass
from pathlib import Path

from ._diagnostics import Diagnostic

#: The words the DSL refuses as a tensor name. Function names are allowed.
RESERVED = frozenset({"Tensor", "Parameter", "true", "false"})


@dataclass(frozen=True)
class Input:
    name: str
    #: "input", "parameter", or "scalar" for a Python number in the code, which the DSL
    #: can only declare as an input of rank 0.
    role: str
    #: The argument's name, the parameter's path in the module, or the number.
    source: str
    shape: tuple[int, ...]
    dtype: str
    line: int


@dataclass(frozen=True)
class Operation:
    name: str
    function: str
    #: Tensor names by operand position. A tensor read twice appears twice.
    operands: tuple[str, ...]
    shape: tuple[int, ...]
    dtype: str
    line: int
    target: str
    node: str
    location: str | None


@dataclass(frozen=True)
class Program:
    dsl: str
    inputs: tuple[Input, ...]
    operations: tuple[Operation, ...]
    output: str
    #: Notices only. An error raises `ExportError` instead.
    diagnostics: tuple[Diagnostic, ...]

    def save(self, path) -> None:
        """Write the DSL as UTF-8. A failure leaves an existing file as it was."""
        path = Path(path).resolve()
        partial = path.with_name(f".{path.name}.{secrets.token_hex(4)}")
        try:
            with open(partial, "x", encoding="utf-8", newline="\n") as file:
                file.write(self.dsl)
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
    """DSL text under construction, one statement per line."""

    def __init__(self, comments: list[str]):
        self._lines = [f"# {c}" for c in comments]

    def assign(self, name: str, expression: str, comment: str | None = None) -> int:
        self._lines.append(f"{name} = {expression}" + (f"  # {comment}" if comment else ""))
        return len(self._lines)

    def text(self) -> str:
        return "\n".join(self._lines) + "\n"
