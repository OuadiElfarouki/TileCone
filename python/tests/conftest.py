import pytest
import torch
from torch.utils._pytree import tree_leaves

import tilecone


@pytest.fixture(autouse=True)
def accepted_calls_run(monkeypatch):
    """Run every call that is exported. `torch.export` gives a shape to some calls that
    PyTorch refuses to run."""
    capture = tilecone.capture

    def capture_and_run(target, inputs, kwargs=None, *, output=None):
        program = capture(target, inputs, kwargs, output=output)
        args = (inputs,) if isinstance(inputs, torch.Tensor) else inputs
        if any(x.is_meta for x in args):
            return program
        with torch.no_grad():
            result = target(*args, **(kwargs or {}))
        shown = [x for x in tree_leaves(result) if isinstance(x, torch.Tensor)][output or 0]
        [found] = [o for o in program.operations if o.name == program.output]
        assert (tuple(shown.shape), str(shown.dtype)) == (found.shape, f"torch.{found.dtype}")
        return program

    monkeypatch.setattr(tilecone, "capture", capture_and_run)
