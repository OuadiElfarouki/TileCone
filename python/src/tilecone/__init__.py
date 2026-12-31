"""Translate a small PyTorch computation into TileCone DSL."""

from ._diagnostics import Diagnostic, ExportError
from ._program import Group, Input, Operation, Program
from ._capture import capture


def show(target, inputs, kwargs=None, *, output=None, browser=False, height=640) -> None:
    """Capture one call, as `capture` does, and open it in TileCone, as `Program.show` does."""
    capture(target, inputs, kwargs, output=output).show(browser=browser, height=height)


__all__ = ["capture", "show", "Program", "Input", "Operation", "Group", "Diagnostic", "ExportError"]
