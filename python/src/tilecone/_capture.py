"""Capture a computation, check it and write it as DSL.

The capture is strict `torch.export` without decomposition. The reasons, and what no
capture can show, are in docs/pytorch_py_milestone/p2_0/DECISIONS.md.
"""

import inspect
import math
import os
import re
import warnings

import torch
from torch.export.graph_signature import InputKind, OutputKind, TensorArgument

from ._diagnostics import ExportError, Rejection, error, notice
from ._mappings import DTYPES, SPLITS, Call, Scalar, bind, dtype_of, is_dropout, returns_its_input, shape_of, split_of, translate
from ._program import Group, Input, Names, Operation, Program, Source

#: PyTorch releases the exporter has been tested with.
TESTED_TORCH = ("2.14", "2.15", "2.16")

# TileCone reads one layer at a time.
MAX_OPERATIONS = 64
MAX_EDGES = 128
MAX_RANK = 8
# TileCone refuses a tensor whose size in bytes is not an exact JavaScript number.
MAX_TENSOR_BYTES = 2**53 - 1

_ONE_LAYER = "Export one layer at a time."
_LIBRARY = (os.path.dirname(torch.__file__) + os.sep, os.path.dirname(__file__) + os.sep)


class _Function(torch.nn.Module):
    """`torch.export` accepts modules only."""

    def __init__(self, function):
        super().__init__()
        self._function = function

    def forward(self, *args, **kwargs):
        return self._function(*args, **kwargs)


def capture(target, inputs, kwargs=None, *, output=None) -> Program:
    """Translate one call of `target`, a module or a Python function, into DSL.

    `inputs` is the tensor to call it with, or a tuple of them. `kwargs` holds arguments by
    name: tensors, and plain values such as `need_weights=False`. When the call returns
    several tensors, `output` is the position of the one to show, counting tensors only.

    Shapes, dtypes and Python branches are those of this call. Capture runs the Python code
    of `target`, so use it on code you trust. Raises `ExportError` when any part cannot be
    represented.
    """
    arguments, args, kwargs, registered, notices = _check_call(target, inputs, kwargs)
    module = target if isinstance(target, torch.nn.Module) else _Function(target)
    try:
        exported, writes_state = _export(module, args, kwargs)
    except Exception as cause:
        raise ExportError([error(
            "CAPTURE_REFUSED", f"torch.export stopped with {type(cause).__name__}",
            "The original exception is this error's __cause__. Branches and shapes that depend on "
            "tensor values are a common reason.",
        )]) from cause
    notices += _unread(exported, registered)
    paths = {path for path, _ in torch.nn.Module.named_modules(module, remove_duplicate=False)}
    return _build(exported, writes_state, arguments, notices, _mode(target), output, paths)


def _export(module, args, kwargs):
    """The exported program, and whether the call wrote Python state that outlives it.

    A counter or a cache can make the next call take another branch. The graph does not
    show it. PyTorch says so only in a warning, which is matched by its text; the tests
    fail if a release changes it.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exported = torch.export.export(module, args, kwargs, strict=True)
    writes_state = False
    for w in caught:
        if "side effects happened in the model.forward" in str(w.message):
            writes_state = True
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return exported, writes_state


# -------------------------------------------------------------- before capture


def _check_call(target, inputs, kwargs):
    """Hazards that the captured graph does not show. Returns the tensor arguments by name,
    the call as it was given, the paths each parameter is registered
    under, and notices."""
    version = torch.__version__
    if not version.startswith(tuple(v + "." for v in TESTED_TORCH)):
        raise ExportError([error("TORCH_UNTESTED", f"PyTorch {version} has not been tested",
                                 f"Use {' or '.join(TESTED_TORCH)}.")])
    if isinstance(target, torch.jit.ScriptModule) or hasattr(target, "_orig_mod"):
        raise ExportError([error("CALLABLE_UNSUPPORTED", "a scripted or compiled module",
                                 "Pass the original module.")])
    if not isinstance(target, torch.nn.Module) and not inspect.isfunction(target):
        raise ExportError([error("CALLABLE_UNSUPPORTED", f"cannot capture a {type(target).__name__}",
                                 "Pass a torch.nn.Module or a Python function.")])
    args = (inputs,) if isinstance(inputs, torch.Tensor) else inputs
    if not isinstance(args, (tuple, list)):
        raise ExportError([error("INPUT_UNSUPPORTED", "inputs must be a tensor or a tuple of tensors")])
    if not isinstance(kwargs := kwargs or {}, dict):
        raise ExportError([error("INPUT_UNSUPPORTED", "kwargs must be a dict of arguments by name")])
    for i, arg in enumerate(args):
        if not _is_dense(arg):
            raise ExportError([error("INPUT_UNSUPPORTED", f"input {i} is not a dense tensor",
                                     "Pass a number, a flag or None by name in kwargs.")])
    for name, arg in kwargs.items():
        if not _is_dense(arg) and not isinstance(arg, _PLAIN):
            raise ExportError([error("INPUT_UNSUPPORTED", f"argument {name} is neither a dense tensor nor a plain value",
                                     "Build it inside a function that takes its tensors.")])
    try:
        signature = inspect.signature(target.forward if isinstance(target, torch.nn.Module) else target)
    except (TypeError, ValueError) as cause:
        raise ExportError([error("CALLABLE_UNSUPPORTED", "the arguments of forward cannot be read",
                                 "Give the module a forward written in Python.")]) from cause
    try:
        bound = signature.bind(*args, **kwargs)
    except TypeError as cause:
        raise ExportError([error("INPUT_UNSUPPORTED", "the inputs do not match the arguments")]) from cause
    # The names of the positional arguments come first. The keywords follow in the order of
    # the call, which a hook can observe and in which the capture lists them.
    named = []
    for name, value in bound.arguments.items():
        named += ([(f"{name}_{i}", v) for i, v in enumerate(value)]
                  if signature.parameters[name].kind is inspect.Parameter.VAR_POSITIONAL else [(name, value)])
    named = [*named[:len(args)], *kwargs.items()]
    arguments = [(name, value) for name, value in named if isinstance(value, torch.Tensor)]

    problems, notices = [], []
    if any(torch.is_autocast_enabled(d) for d in {"cpu", *(v.device.type for _, v in arguments)} - {"meta"}):
        problems.append(error("AUTOCAST_ACTIVE", "autocast changes dtypes without recording a cast",
                              "Capture outside the autocast region."))

    module = target if isinstance(target, torch.nn.Module) else None
    registered: dict[int, list[str]] = {}
    tensors, parameters = {}, []
    # Not its truth value, which is False for a module whose `__len__` returns 0.
    if module is not None:
        # From the base class, since a module may override these with fewer arguments.
        owned = list(torch.nn.Module.named_parameters(module, remove_duplicate=False))
        parameters = list(dict.fromkeys(id(value) for _, value in owned))
        for name, value in [*owned, *torch.nn.Module.named_buffers(module, remove_duplicate=False)]:
            registered.setdefault(id(value), []).append(name)
            tensors[id(value)] = value
    # The storage comparison below needs ordinary memory.
    for key, value in tensors.items():
        if not _is_dense(value):
            problems.append(error("INPUT_UNSUPPORTED", f"{registered[key][0]} is not a dense tensor"))
    if problems:
        raise ExportError(problems)
    # One tensor passed twice is one tensor. Two tensors on the same memory are not.
    passed = list({id(v): v for _, v in arguments}.values())
    if _share_memory([*passed, *tensors.values()]):
        problems.append(error("INPUTS_SHARE_STORAGE", "two inputs or parameters use the same memory", "Pass clones."))
    if problems:
        raise ExportError(problems)

    for paths in registered.values():
        if len(paths) > 1:
            notices.append(notice("PARAMETER_HAS_TWO_NAMES", f"{', '.join(paths)} are one tensor"))
    for name, value in named:
        if not isinstance(value, torch.Tensor):
            notices.append(notice("ARGUMENT_FIXED", f"argument {name} keeps its value in this call"))
    for name, parameter in signature.parameters.items():
        if name not in bound.arguments and parameter.default is not inspect.Parameter.empty:
            notices.append(notice("ARGUMENT_DEFAULTED", f"argument {name} kept its default value"))
    # Not in the form of the signature: a hook or a wrapper can tell a keyword from a position.
    return arguments, tuple(args), dict(kwargs), [registered[p] for p in parameters], notices


#: Arguments that capture fixes. TileCone shows tensors only.
_PLAIN = (bool, int, float, str, type(None))


def _is_dense(value) -> bool:
    return type(value) in (torch.Tensor, torch.nn.Parameter) and value.layout == torch.strided


def _share_memory(tensors) -> bool:
    """Whether two storages overlap. Two storage objects can hold the same memory, as with
    `torch.frombuffer`. Parts of one storage count, even when the tensors do not overlap."""
    storages = [t.untyped_storage() for t in tensors]
    # Meta tensors have no address, so only one storage behind two of them shows.
    meta = [s._cdata for s in storages if s.device.type == "meta"]
    if len(set(meta)) < len(meta):
        return True
    ranges = sorted((str(s.device), s.data_ptr(), s.data_ptr() + s.nbytes())
                    for s in storages if s.nbytes() and s.device.type != "meta")
    return any(a == b and end > start for (a, _, end), (b, start, _) in zip(ranges, ranges[1:]))


def _unread(exported, registered) -> list:
    """Strict capture leaves out a parameter that no operation reads, so nothing declares it."""
    read = {s.target for s in exported.graph_signature.input_specs if s.kind is InputKind.PARAMETER}
    unread = [paths[0] for paths in registered if read.isdisjoint(paths)]
    if not unread:
        return []
    return [notice("PARAMETER_NOT_READ", f"no operation reads the values of {', '.join(unread)}, so the program leaves "
                   f"{'it' if len(unread) == 1 else 'them'} out")]


def _mode(target) -> str | None:
    if not isinstance(target, torch.nn.Module):
        return None
    modes = {m.training for m in target.modules()}
    return "mixed training and eval" if len(modes) > 1 else "training" if modes.pop() else "eval"


# --------------------------------------------------------------- after capture


def _location(node) -> str | None:
    """The innermost recorded line outside PyTorch and this package."""
    frames = re.findall(r'File "([^"]+)", line (\d+)', node.meta.get("stack_trace") or "")
    own = [f for f in frames if not f[0].startswith(_LIBRARY)]
    return f"{os.path.basename(own[-1][0])}:{own[-1][1]}" if own else None


def _where(node) -> dict:
    node = split_of(node) or node
    return {"target": str(node.target), "node": node.name, "location": _location(node)}


def _constant(message, hint) -> Rejection:
    return Rejection("CONSTANT_UNSUPPORTED", message, hint)


def _hazard(node) -> Rejection | None:
    """An operation that is unsafe to reorder, drop or read as a function of its inputs."""
    if split_of(node):
        return None
    if not isinstance(node.target, torch._ops.OpOverload):
        return Rejection("OPERATION_UNSUPPORTED", "not a tensor operator")
    # `torch.tensor(2.)` in the code is captured as a copy of a constant, then `detach_` on it.
    if str(node.target) == "aten.lift_fresh_copy.default":
        return _constant("creates a tensor from values in the code", "Pass it as an argument, or use a Python number.")
    if str(node.target) == "aten.detach_.default" and str(node.args[0].target) == "aten.lift_fresh_copy.default":
        return None
    if node.target._schema.is_mutable:
        return Rejection("MUTATION", "writes to a tensor in place", "Use the operation that returns a new tensor.")
    if torch.Tag.nondeterministic_seeded in node.target.tags and not (_is_attention(node) and bind(node)["dropout_p"] == 0):
        return Rejection("RANDOM", "an operation that can draw random numbers",
                         "Turn dropout off with eval() on the module or training=False, and p from 0 to 1." if is_dropout(node)
                         else "Pass dropout_p=0." if _is_attention(node) else None)
    if not isinstance(node.meta.get("val"), torch.Tensor):
        return Rejection("OPERATION_UNSUPPORTED", "does not return one tensor")
    return None


def _is_attention(node) -> bool:
    """PyTorch marks attention as random for the dropout it can apply."""
    return str(node.target) == "aten.scaled_dot_product_attention.default"


def _tensor_problem(node) -> Rejection | None:
    value = node.meta["val"]
    if not all(type(d) is int for d in value.shape):
        return Rejection("SHAPE_NOT_FIXED", "a shape depends on tensor values")
    if value.layout != torch.strided:
        return Rejection("INPUT_UNSUPPORTED", "not a dense tensor")
    if value.dtype not in DTYPES:
        return Rejection("DTYPE_UNSUPPORTED", f"dtype {str(value.dtype).removeprefix('torch.')}; "
                         f"only {', '.join(DTYPES.values())} are supported")
    if len(value.shape) > MAX_RANK:
        return Rejection("LIMIT_RANK", f"rank {len(value.shape)}; the limit is {MAX_RANK}")
    if 0 in value.shape:
        return Rejection("SHAPE_EMPTY", f"shape {list(value.shape)} has an extent of 0")
    return _size_problem(value.shape, value.dtype)


def _size_problem(shape, dtype) -> Rejection | None:
    if dtype.itemsize * math.prod(shape) > MAX_TENSOR_BYTES:
        return Rejection("LIMIT_TENSOR", f"shape {list(shape)}; the limit is {MAX_TENSOR_BYTES} bytes")
    return None


def _check_intermediates(call) -> None:
    """The tensors that only the DSL has, which the captured graph says nothing about."""
    for operand in call.operands:
        if isinstance(operand, Call):
            if problem := _size_problem(operand.shape, dtype_of(operand)):
                problem.message = f"an intermediate {operand.function} of {problem.message}"
                raise problem
            _check_intermediates(operand)


def _output(exported, placeholders, choice) -> tuple[torch.fx.Node, list[torch.fx.Node], int]:
    """The returned tensor to show, the others, and how many the call returns, or a rejection."""
    specs = exported.graph_signature.output_specs
    if any(s.kind is not OutputKind.USER_OUTPUT for s in specs):
        raise Rejection("MUTATION", "the call changes an input, a parameter or a buffer")
    returned = next(n for n in exported.graph.nodes if n.op == "output").args[0]
    # A result may also hold None and numbers, as `nn.MultiheadAttention` does without weights.
    tensors = [n for s, n in zip(specs, returned, strict=True) if isinstance(s.arg, TensorArgument)]
    if not tensors:
        raise Rejection("OUTPUT_UNSUPPORTED", "the call returns no tensor")
    # `1.0` and `True` are in the range too.
    valid = len(set(tensors)) == 1 if choice is None else type(choice) is int and choice in range(len(tensors))
    if not valid:
        listed = ", ".join(f"{i} of shape {list(shape_of(n))}" for i, n in enumerate(tensors))
        raise Rejection("OUTPUT_NOT_CHOSEN", f"the call returns {'these tensors' if len(tensors) > 1 else 'one tensor'}: {listed}",
                        "TileCone shows one result. Choose it with output=0, for example, or --output 0 on the command line.")
    chosen = tensors[choice or 0]
    if chosen in placeholders:
        raise Rejection("OUTPUT_IS_INPUT", "the call returns an input unchanged",
                        "TileCone shows results that an operation produces.")
    return chosen, [n for n in dict.fromkeys(tensors) if n is not chosen], len(tensors)


def _live(output) -> set[torch.fx.Node]:
    """Everything the output is computed from."""
    seen, pending = set(), [output]
    while pending:
        node = pending.pop()
        if node not in seen:
            seen.add(node)
            pending += node.all_input_nodes
    return seen


_NOT_ROW_MAJOR = "not stored in row-major order, which TileCone assumes"


def _build(exported, writes_state, arguments, notices, mode, choice, paths) -> Program:
    heading = ["Captured from one PyTorch call. Shapes and Python branches are those of that call."]
    if mode:
        heading.append(f"Module mode: {mode}.")
    problems = []
    report = lambda r, **where: problems.append(error(r.code, r.message, r.hint, **where))
    placeholders = {n.name: n for n in exported.graph.nodes if n.op == "placeholder"}
    nodes = []
    for node in exported.graph.nodes:
        if node.op in ("placeholder", "output"):
            continue
        # `x.float()` also captures an assertion on x. It has no result, and dtypes, devices
        # and layouts are checked here anyway.
        if str(node.target) == "aten._assert_tensor_metadata.default":
            continue
        if str(node.target) in SPLITS:  # Its parts stand for it.
            continue
        if returns_its_input(node):
            node.replace_all_uses_with(node.args[0])
        else:
            nodes.append(node)

    # Hazards count even in a branch that is dropped below, as do the limits.
    for node in nodes:
        if hazard := _hazard(node):
            report(hazard, **_where(node))
    # A buffer updated in place also counts as state, and is already reported.
    if writes_state and not any(p.code == "MUTATION" for p in problems):
        report(Rejection("PYTHON_STATE", "the call changes Python state that outlives it, so another call may differ",
                         "Remove counters, caches and other writes to attributes or globals."))
    edges = sum(len(_operands(n)) for n in nodes)
    if len(nodes) > MAX_OPERATIONS:
        report(Rejection("LIMIT_OPERATIONS", f"{len(nodes)} operations; the limit is {MAX_OPERATIONS}", _ONE_LAYER))
    if edges > MAX_EDGES:
        report(Rejection("LIMIT_EDGES", f"{edges} operands; the limit is {MAX_EDGES}", _ONE_LAYER))
    try:
        output, others, returned = _output(exported, placeholders.values(), choice)
        if others:
            # In the text too, or a saved file would pass for the whole call.
            heading.append(f"The call returns {returned} tensors. This program computes the one at position {choice}. "
                           "Work that only the others need is left out.")
            shapes = ", ".join(str(list(shape_of(n))) for n in others)
            notices.append(notice("RESULT_LEFT_OUT", f"the call also returns {'a tensor' if len(others) == 1 else 'tensors'} of shape "
                                  f"{shapes}, which the program leaves out"))
    except Rejection as rejection:
        report(rejection)
    if problems:
        raise ExportError(problems)

    user, parameters = [], []
    for spec in exported.graph_signature.input_specs:
        if spec.kind is InputKind.USER_INPUT:
            if isinstance(spec.arg, TensorArgument):
                user.append(placeholders[spec.arg.name])
        elif spec.kind is InputKind.PARAMETER:
            parameters.append((placeholders[spec.arg.name], "parameter", spec.target))
        elif spec.kind is InputKind.BUFFER:
            report(Rejection("BUFFER_UNSUPPORTED", f"reads the buffer {spec.target}", "Pass it as an argument."))
        else:
            report(_constant("reads a tensor that is neither an argument nor registered",
                             "Pass it as an argument, or export the module that owns it."))
    if [(shape_of(n), dtype_of(n)) for n in user] != [(tuple(v.shape), v.dtype) for _, v in arguments]:
        raise ExportError([error("RESULT_MISMATCH", "the capture has other arguments than the call",
                                 "This is a fault in the exporter.")])

    declared, comments = [], {}
    first: dict[int, tuple] = {}
    for node, (name, value) in zip(user, arguments):
        if id(value) in first:
            kept, names = first[id(value)]
            node.replace_all_uses_with(kept)
            names.append(name)
            continue
        first[id(value)] = node, [name]
        declared.append((node, "input", name))
    for kept, (name, *more) in first.values():
        if more:
            comments.setdefault(kept, []).insert(0, f"also passed as {' and '.join(more)}")
            notices.append(notice("ARGUMENTS_ARE_ONE_TENSOR", f"{', '.join([name, *more])} are one tensor, declared as {name}"))
    declared += parameters
    stored = {node: value for node, (_, value) in zip(user, arguments)}
    for node, role, source in declared:
        # A reshape of it may copy in PyTorch where TileCone sees a view.
        if not (stored[node] if role == "input" else exported.state_dict[source]).is_contiguous():
            comments.setdefault(node, []).append(_NOT_ROW_MAJOR)
            notices.append(notice("NOT_ROW_MAJOR", f"{role} {source} is {_NOT_ROW_MAJOR}"))
    live = _live(output)
    found = {}
    for node, role, source in declared:
        if problem := _tensor_problem(node):
            found[node] = problem.code
            problem.message = f"{role} {source}: {problem.message}"
            report(problem)
    calls = []
    for node in nodes:
        if node not in live:
            # Unused parts say nothing, and a split without a used part is reported once.
            split = split_of(node)
            if not split or live.isdisjoint(split.users) and node is next(iter(split.users)):
                notices.append(notice("OPERATION_DROPPED", "the result does not use this operation", **_where(node)))
            continue
        try:
            if problem := _tensor_problem(node):
                found[node] = problem.code
                # Reported where it starts, not again at every operation after it.
                if all(found.get(n) != problem.code for n in (split_of(node) or node).all_input_nodes):
                    raise problem
                continue
            call = translate(node)
            _check_intermediates(call)
            calls.append((node, call))
        except Rejection as rejection:
            report(rejection, **_where(node))
    if problems:
        raise ExportError(problems)
    for node, role, source in declared:
        if node not in live:
            notices.append(notice("INPUT_UNUSED", f"the result does not use {role} {source}"))
    return _emit(heading, declared, comments, calls, output, notices, paths)


def _operands(node) -> list[torch.fx.Node]:
    """Operand slots, counting a tensor once per slot."""
    slots = []
    torch.fx.node.map_arg((node.args, node.kwargs), slots.append)
    return slots


def _module_call(key: str) -> tuple[str, int]:
    """The module and which call of it this is, from a key of `nn_module_stack`. PyTorch does not
    document the form: `1267811` for the first call of a module, `1267811@1` for the second."""
    module, _, repeated = key.partition("@")
    return module, int(repeated) + 1 if repeated.isdigit() else 1


def _groups(calls: list[tuple[str, tuple]], paths: set[str]) -> tuple[Group, ...]:
    """The operations of each submodule that the captured module calls, from every operation's
    name and its stack of (key, path, class), outermost first."""
    # A module that only wraps another says nothing about its parts, so look inside.
    depth = 0
    while calls and len(calls[0][1]) > depth and len({stack[depth:depth + 1] for _, stack in calls}) == 1:
        depth += 1
    members: dict[tuple, list[str]] = {}
    for name, stack in calls:
        if len(stack) > depth:
            members.setdefault(stack[depth], []).append(name)
    found, last_call, modules = [], {}, {}
    for (key, path, kind), names in members.items():
        module, call = _module_call(key)
        # A module that a function finds by itself has no path, and PyTorch records an
        # expression of its own in place of one. A path can also be blank.
        registered = path in paths and bool(path.strip())
        name = path if registered else kind.rpartition(".")[2]
        # PyTorch counts the calls through each variable apart, so a class name counts on.
        call = last_call[module, name] = max(call, last_call.get((module, name), 0) + 1)
        if len(names) > 1:
            found.append((module, registered, name, call, names))
            modules.setdefault(name, {}).setdefault(module, len(modules[name]) + 1)
    groups = []
    for module, registered, name, call, names in found:
        # Two modules of one class are told apart by their order.
        label = name if registered or len(modules[name]) == 1 else f"{name} #{modules[name][module]}"
        groups.append(Group(f"{label} ({call})" if call > 1 else label, tuple(names)))
    return tuple(groups)


def _emit(heading, declared, comments, calls, output, notices, paths) -> Program:
    source, names = Source(heading), Names()
    of, inputs, operations, notices, stacks = {}, [], [], list(notices), []
    for node, role, path in declared:
        name = of[node] = names.take(path)
        shape, dtype = shape_of(node), DTYPES[dtype_of(node)]
        line = source.assign(name, f"{'Tensor' if role == 'input' else 'Parameter'}"
                                   f"({', '.join([*map(str, shape), f'dtype={dtype}'])})")
        for clause in comments.get(node, []):
            source.comment(line, clause)
        inputs.append(Input(name, role, path, shape, dtype, line))

    def write(node, call) -> str:
        operands = [write(node, o) if isinstance(o, Call) else str(o) if isinstance(o, Scalar) else of[o]
                    for o in call.operands]
        name = names.number(call.function)
        line = source.assign(name, call.written(operands))
        if call.omitted:
            # The comment keeps what the notice says for a reader of the DSL alone. Tests read
            # the "without" clause to evaluate the text.
            source.comment(line, f"without {call.omitted}")
            if call.omitted_cost:
                source.comment(line, call.omitted_cost)
            notices.append(notice("ARGUMENT_OMITTED", f"{name} leaves out {call.omitted}. It changes values, but no "
                                  f"shape or dependency. {call.omitted_cost or 'TileCone counts the same work with it'}",
                                  **_where(node)))
        if call.not_counted:
            source.comment(line, call.not_counted)
            notices.append(notice("INTERMEDIATE_NOT_COUNTED", f"{name}: {call.not_counted}", **_where(node)))
        operations.append(Operation(name, call.function, tuple(operands), call.shape, DTYPES[dtype_of(call)], line, **_where(node)))
        stack = (split_of(node) or node).meta.get("nn_module_stack") or {}
        stacks.append((name, tuple((key, *module) for key, module in stack.items())))
        return name

    for node, call in calls:
        first = len(operations)
        of[node] = write(node, call)
        *extra, last = operations[first:]
        if extra:
            message = (f"written as {', '.join(o.function for o in extra)} and {last.function}, so "
                       f"{', '.join(o.name for o in extra)} {'is a tensor of its own' if len(extra) == 1 else 'are tensors of their own'} "
                       f"in TileCone{'. ' + call.split_note if call.split_note else ''}")
            # On the last line, the one PyTorch's result is bound to.
            source.comment(last.line, message)
            notices.append(notice("OPERATION_SPLIT", message, **_where(node)))
    if len(operations) > MAX_OPERATIONS:
        raise ExportError([error("LIMIT_OPERATIONS", f"{len(operations)} DSL operations; the limit is {MAX_OPERATIONS}", _ONE_LAYER)])
    return Program(source.text(), tuple(inputs), tuple(operations), of[output], tuple(notices), _groups(stacks, paths))
