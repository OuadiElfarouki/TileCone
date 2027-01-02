"""The `tilecone` command: `show`, for a function or module in a Python file."""

import argparse
import importlib.util
import inspect
import re
import sys
import traceback
from pathlib import Path

import torch

from ._capture import capture
from ._diagnostics import ExportError
from ._mappings import DTYPES

#: The name the file runs under. Neither `__main__`, so that a script's own work is skipped,
#: nor the file's own name, which could replace a module already loaded.
_MODULE = "__tilecone__"

_DTYPES = {name: dtype for dtype, name in DTYPES.items()}

_ABOUT = """\
Open one call of a PyTorch function or module in TileCone, in the default browser.

This runs FILE, as `python FILE` does, except for the part under `if __name__ == "__main__"`.
Use it on code you trust."""

_MORE = """\
NAME is one of:
  a function of the input tensors
  a module
  a module class, or a function that returns a module, that needs no arguments. If yours does, add
  a function to FILE:
      def example(): return Attention(64, 4)
A function with no required argument is called to make a module.

A module is shown in eval mode.

example:
  tilecone show model.py:Attention --input 2,16,64"""


def main(argv=None) -> None:
    args = _arguments(argv)
    file, name = args.target
    target = _find(file, name)
    if isinstance(target, torch.nn.Module):
        # Dropout that is on is rejected, and this module serves no one else.
        target.eval()
        # A module that mixes dtypes does so on purpose, and converting it would show another program.
        if args.dtype and len({x.dtype for x in (*target.parameters(), *target.buffers()) if x.is_floating_point()}) == 1:
            target.to(_DTYPES[args.dtype])
    try:
        # Capture reads shapes and dtypes only. No dtype is PyTorch's default, which FILE may have set.
        inputs = tuple(torch.zeros(shape, dtype=_DTYPES.get(args.dtype)) for shape in args.input)
    except (RuntimeError, TypeError) as error:
        sys.exit(f"tilecone: PyTorch cannot make the inputs. {str(error).splitlines()[0]}")
    try:
        program = capture(target, inputs, output=args.output)
    except ExportError as error:
        cause = "".join(traceback.format_exception_only(error.__cause__)) if error.__cause__ else ""
        # A function that makes a module from a size fails here too, for a reason PyTorch cannot know.
        maker = f"If {name} makes a module, it must need no arguments." if cause and inspect.isfunction(target) else ""
        sys.exit(f"{error}\n{cause}{maker}".rstrip())
    try:
        if args.save:
            program.save(args.save)
            program._print_left_out()
        else:
            program.show(browser=True)
    except (OSError, RuntimeError) as error:
        sys.exit(f"tilecone: {error}")


def _arguments(argv):
    parser = argparse.ArgumentParser(prog="tilecone", description="See what a tile of a PyTorch computation needs.")
    commands = parser.add_subparsers(required=True, metavar="COMMAND")
    show = commands.add_parser("show", help="open a function or module of a Python file in TileCone", description=_ABOUT,
                               epilog=_MORE, formatter_class=argparse.RawDescriptionHelpFormatter)
    show.add_argument("target", type=_target, metavar="FILE:NAME", help="for example model.py:Attention")
    show.add_argument("--input", type=_shape, action="append", required=True, metavar="SHAPE",
                      help="the shape of an input tensor, for example 2,16,64. Once for each input, in order")
    show.add_argument("--dtype", choices=_DTYPES,
                      help="of the inputs. A module is converted to it too, unless it mixes dtypes. Without this option "
                           "the inputs have PyTorch's default, float32, and the module is as FILE makes it")
    show.add_argument("--output", type=int, metavar="N",
                      help="the position of the tensor to show, from 0, when the call returns several")
    show.add_argument("--save", type=_destination, metavar="FILE",
                      help="write a .html page or a .tc program, and open nothing")
    return parser.parse_args(argv)


def _target(text: str) -> tuple[Path, str]:
    file, _, name = text.rpartition(":")
    if not file or not name:
        raise argparse.ArgumentTypeError(f"{text!r} is not FILE:NAME, such as model.py:Attention")
    path = Path(file)
    if path.suffix != ".py" or not path.is_file():
        raise argparse.ArgumentTypeError(f"there is no Python file {file}")
    return path.resolve(), name


def _shape(text: str) -> tuple[int, ...]:
    if not re.fullmatch(r"[0-9]+(,[0-9]+)*", text):
        raise argparse.ArgumentTypeError(f"{text!r} is not a shape, such as 2,16,64")
    return tuple(map(int, text.split(",")))


def _destination(text: str) -> Path:
    path = Path(text).resolve()  # Before FILE runs, which may change the working directory.
    if path.suffix.lower() not in (".html", ".tc"):
        raise argparse.ArgumentTypeError(f"{text!r} ends in neither .html nor .tc")
    if not path.parent.is_dir():
        raise argparse.ArgumentTypeError(f"there is no directory {path.parent}")
    return path


def _find(file: Path, name: str):
    """What `name` stands for in `file`: a function of tensors or a module."""
    spec = importlib.util.spec_from_file_location(_MODULE, file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE] = module
    # As `python FILE` has them: its neighbours can be imported, and this command's options are not its own.
    sys.path.insert(0, str(file.parent))
    sys.argv = [str(file)]
    try:
        spec.loader.exec_module(module)
    except SystemExit as stop:  # With code 0 the command would look as if it had worked.
        sys.exit(f"tilecone: {file.name} exited with {stop.code!r} before {name} was read")
    if not hasattr(module, name):
        own = [n for n, v in vars(module).items() if isinstance(v, torch.nn.Module) or getattr(v, "__module__", None) == _MODULE
               and (inspect.isfunction(v) or isinstance(v, type) and issubclass(v, torch.nn.Module))]
        sys.exit(f"tilecone: {file.name} has no {name}" + (f". It has {', '.join(own)}" if own else ""))
    found = getattr(module, name)
    is_class = isinstance(found, type) and issubclass(found, torch.nn.Module)
    if not is_class and not inspect.isfunction(found):
        return found
    parameters = inspect.signature(found).parameters.values()
    required = [p.name for p in parameters if p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
    if is_class and required:
        sys.exit(f"tilecone: {name} needs {', '.join(required)}. Add a function to {file.name} that makes one, such as\n"
                 f"    def example(): return {name}(...)\nand show {file.name}:example")
    if not is_class and (required or any(p.kind is p.VAR_POSITIONAL for p in parameters)):
        return found
    try:
        made = found()
    except Exception as error:
        error.add_note(f"tilecone called {name} without arguments, to make a module. If it needs some, add a function to "
                       f"{file.name} that calls it with them, and show that one.")
        raise
    if not isinstance(made, torch.nn.Module):
        sys.exit(f"tilecone: {name} needs no arguments, so it was called to make a module, and returned a value of type {type(made).__name__}")
    return made
