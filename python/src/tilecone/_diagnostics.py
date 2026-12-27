"""What the exporter reports: a stable code, a message and where it applies.

A diagnostic can be shared, so it holds no tensor value, no absolute path and no text of
an exception raised by PyTorch or by the user's code. That exception, if any, is the
`__cause__` of the `ExportError`.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Diagnostic:
    code: str
    severity: str  # "error" or "notice"
    message: str
    hint: str | None = None
    #: The captured operation, for example "aten.add.Tensor", and its node in the graph.
    target: str | None = None
    node: str | None = None
    #: "file.py:12", when the capture recorded a line outside PyTorch.
    location: str | None = None

    def __str__(self) -> str:
        where = f"{self.location}: " if self.location else ""
        what = f" [{self.target}]" if self.target else ""
        hint = f" {self.hint}" if self.hint else ""
        return f"{where}{self.code}: {self.message}{what}{hint}"


class ExportError(Exception):
    """The computation was not translated. There is no partial program."""

    def __init__(self, diagnostics):
        self.diagnostics = tuple(diagnostics)
        super().__init__("\n".join(map(str, self.diagnostics)))


class Rejection(Exception):
    """Raised while checking one operation, and reported with its location."""

    def __init__(self, code: str, message: str, hint: str | None = None):
        super().__init__(message)
        self.code, self.message, self.hint = code, message, hint


def error(code: str, message: str, hint: str | None = None, **where) -> Diagnostic:
    return Diagnostic(code, "error", message, hint, **where)


def notice(code: str, message: str, hint: str | None = None, **where) -> Diagnostic:
    return Diagnostic(code, "notice", message, hint, **where)
