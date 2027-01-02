"""The `tilecone` command gives the program that the call in Python gives."""

import importlib.util
import pkgutil
import sys
import tomllib
from pathlib import Path

import pytest
import torch

import tilecone
from tilecone._cli import main

FILE = '''
import sys
import torch
from cli_neighbour import SCALE

ARGUMENTS = sys.argv

class Block(torch.nn.Module):
    def __init__(self, width=8):
        super().__init__()
        self.mlp = torch.nn.Sequential(torch.nn.Linear(width, 16), torch.nn.ReLU(), torch.nn.Linear(16, width))
        self.drop = torch.nn.Dropout(0.1)

    def forward(self, x):
        return self.drop(x + self.mlp(x)) * SCALE

class Sized(Block):
    def __init__(self, width, *, depth):
        super().__init__(width)

def example():
    return Sized(8, depth=1)

block = Block()

class Mixed(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm, self.out = torch.nn.LayerNorm(8), torch.nn.Linear(8, 8).to(torch.bfloat16)

    def forward(self, x):
        return self.out(self.norm(x.to(self.norm.weight.dtype)).to(self.out.weight.dtype))

def build(width):
    return torch.nn.Linear(width, width)

def defaults(x=None, y=None):
    return x + y

def layer(x, w):
    return torch.relu(x @ w)

def variadic(*tensors):
    return tensors[0] + tensors[1]

def two(x):
    return x + x, x @ x

def branch(x):
    return x + 1 if x.sum() > 0 else x

def number(n=3):
    return n

if __name__ == "__main__":
    raise AssertionError("the script's own work ran")
'''


@pytest.fixture
def file(tmp_path, monkeypatch):
    (tmp_path / "cli_neighbour.py").write_text("SCALE = 0.5\n")
    (tmp_path / "model.py").write_text(FILE)
    monkeypatch.setattr(sys, "path", sys.path[:])
    monkeypatch.setattr(sys, "argv", ["tilecone", "show"])
    monkeypatch.chdir(tmp_path)
    yield "model.py"
    for name in ("cli_neighbour", "__tilecone__"):
        sys.modules.pop(name, None)


@pytest.fixture
def opened(monkeypatch):
    """What the command would open in the browser."""
    programs = []
    monkeypatch.setattr(tilecone.Program, "show", lambda self, *, browser: programs.append((self, browser)))
    return programs


def refusal(capsys, *argv) -> str:
    with pytest.raises(SystemExit) as stopped:
        main(["show", *argv])
    # A message as the exit code is printed by Python, and argparse prints its own.
    assert stopped.value.code not in (0, None)
    return capsys.readouterr().err if stopped.value.code == 2 else stopped.value.code


def test_the_package_installs_the_command():
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text("utf-8"))["project"]
    assert pkgutil.resolve_name(project["scripts"]["tilecone"]) is main


@pytest.mark.parametrize("options, call", [
    (["Block", "--input", "2,8"], lambda m: (m.Block().eval(), torch.ones(2, 8))),
    (["example", "--input", "2,8"], lambda m: (m.example().eval(), torch.ones(2, 8))),
    (["block", "--input", "2,8"], lambda m: (m.Block().eval(), torch.ones(2, 8))),
    (["Block", "--input", "2,8", "--dtype", "bfloat16"],
     lambda m: (m.Block().eval().to(torch.bfloat16), torch.ones(2, 8, dtype=torch.bfloat16))),
    (["Mixed", "--input", "2,8", "--dtype", "bfloat16"],
     lambda m: (m.Mixed().eval(), torch.ones(2, 8, dtype=torch.bfloat16))),
    (["layer", "--input", "3,4", "--input", "4,5"], lambda m: (m.layer, (torch.ones(3, 4), torch.ones(4, 5)))),
    (["layer", "--input", "3,4", "--input", "4,5", "--dtype", "float16"],
     lambda m: (m.layer, (torch.ones(3, 4, dtype=torch.float16), torch.ones(4, 5, dtype=torch.float16)))),
    (["variadic", "--input", "3", "--input", "3"], lambda m: (m.variadic, (torch.ones(3), torch.ones(3)))),
    (["two", "--input", "4,4", "--output", "1"], lambda m: (m.two, torch.ones(4, 4), None, 1)),
], ids=lambda value: " ".join(value) if isinstance(value, list) else "")
def test_it_opens_the_program_of_the_call_in_python(file, opened, options, call):
    main(["show", f"{file}:{options[0]}", *options[1:]])
    assert sys.modules["__tilecone__"].ARGUMENTS == [str(Path(file).resolve())]
    spec = importlib.util.spec_from_file_location("model", file)
    spec.loader.exec_module(module := importlib.util.module_from_spec(spec))
    target, inputs, kwargs, output = (*call(module), None, None)[:4]
    # Equal in every field, the source lines and the submodules' groups included.
    assert opened == [(tilecone.capture(target, inputs, kwargs, output=output), True)]


def test_save_writes_the_file_and_opens_nothing(file, opened, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("tilecone._show.page", lambda program: f"<p>{program.output}</p>")
    # The path is the one seen from where the command was given.
    Path(file).write_text("import os\nos.chdir(os.sep)\n" + FILE)
    for name in ("two.tc", "two.html"):
        monkeypatch.chdir(tmp_path)
        main(["show", file + ":two", "--input", "4,4", "--output", "1", "--save", name])
        assert "leaves out" in capsys.readouterr().out
    assert "matmul_1 = matmul(x, x)" in (tmp_path / "two.tc").read_text("utf-8")
    assert (tmp_path / "two.html").read_text("utf-8") == "<p>matmul_1</p>" and opened == []


def test_inputs_have_the_default_dtype_that_the_file_sets(file, opened):
    Path(file).write_text("import torch\ntorch.set_default_dtype(torch.bfloat16)\n" + FILE)
    try:
        main(["show", f"{file}:Block", "--input", "2,8"])
    finally:
        torch.set_default_dtype(torch.float32)
    assert {x.dtype for x in opened[0][0].inputs} == {"bfloat16"}


def test_a_file_that_exits_is_no_success(file, opened, capsys):
    Path(file).write_text("raise SystemExit(0)")
    assert "model.py exited with 0 before layer was read" in refusal(capsys, f"{file}:layer", "--input", "3")


def test_a_maker_that_fails_keeps_its_traceback_and_says_how_it_was_called(file, opened):
    with pytest.raises(TypeError) as failed:
        main(["show", f"{file}:defaults", "--input", "3", "--input", "3"])
    assert "tilecone called defaults without arguments" in failed.value.__notes__[0]


@pytest.mark.parametrize("options, message", [
    (["model.py"], "is not FILE:NAME"),
    (["other.py:layer"], "there is no Python file other.py"),
    (["model.py:layer", "--input", "3,x"], "'3,x' is not a shape"),
    (["model.py:layer", "--save", "layer.txt"], "ends in neither .html nor .tc"),
    (["model.py:layer", "--save", "none/layer.tc"], "there is no directory"),
])
def test_wrong_options_are_refused_before_the_file_runs(file, opened, capsys, options, message):
    assert message in refusal(capsys, *options, "--input", "3,4")
    assert "__tilecone__" not in sys.modules and opened == []


@pytest.mark.parametrize("name, message", [
    ("Blok", "model.py has no Blok. It has Block, Sized, example, block, Mixed, build, defaults, layer, variadic, two, branch, number"),
    ("Sized", "Sized needs width, depth. Add a function to model.py"),
    ("number", "was called to make a module, and returned a value of type int"),
    ("two", "--output 0 on the command line"),
    ("SCALE", "cannot capture a float"),
    # The reason is PyTorch's, which a caller in Python finds as the error's `__cause__`.
    ("branch", "in branch"),
    ("build", "If build makes a module, it must need no arguments."),
])
def test_what_it_cannot_show_is_said_without_a_traceback(file, opened, capsys, name, message):
    assert message in refusal(capsys, f"{file}:{name}", "--input", "4,4")
    assert opened == []


def test_inputs_too_large_to_make_are_refused(file, opened, capsys):
    assert "cannot make the inputs" in refusal(capsys, f"{file}:two", "--input", f"{2**40},{2**40}")


def test_no_browser_names_the_option(file, monkeypatch, capsys):
    monkeypatch.setattr("tilecone._show.page", lambda program: "")
    monkeypatch.setattr("webbrowser.open", lambda url: False)
    assert "--save program.html" in refusal(capsys, f"{file}:two", "--input", "4,4", "--output", "0")
