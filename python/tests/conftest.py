import pytest
import torch

import tilecone


@pytest.fixture(autouse=True)
def accepted_calls_run(monkeypatch):
    """Run every call that is exported. `torch.export` gives a shape to some calls that
    PyTorch refuses to run."""
    capture = tilecone.capture

    def capture_and_run(target, example_inputs):
        program = capture(target, example_inputs)
        with torch.no_grad():
            result = target(*example_inputs)
        shapes = {o.name: o.shape for o in program.operations}
        assert tuple(result.shape) == shapes[program.output]
        return program

    monkeypatch.setattr(tilecone, "capture", capture_and_run)
