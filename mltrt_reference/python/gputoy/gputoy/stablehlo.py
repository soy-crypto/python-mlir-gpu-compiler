"""Emit StableHLO for the static f32 Python tensor graph."""

import re

from .codegen import dependency_order


def _graph_inputs(ordered):
    inputs = {}
    for node in ordered:
        if node.op != "input":
            continue
        if not isinstance(node.name, str) or not node.name:
            raise ValueError("each graph input needs a nonempty string name")
        if node.name in inputs and inputs[node.name] is not node:
            raise ValueError(f"distinct graph inputs share the name {node.name!r}")
        inputs[node.name] = node
    return inputs


def stablehlo_input_names(result):
    """Return the graph input names in the emitted function's argument order."""
    return tuple(_graph_inputs(dependency_order(result)))


def _tensor_type(node):
    dimensions = "".join(f"{dim}x" for dim in node.shape)
    return f"tensor<{dimensions}{node.dtype}>"


def emit_stablehlo(result, entry="main"):
    """Emit a module with one public, tensor-returning function.

    Arguments appear in first-use order, with one argument for each input
    Tensor. stablehlo_input_names() gives the names corresponding to the SSA
    arguments. Using positional SSA names lets graph inputs keep arbitrary
    names without interpolating those names into the IR.
    """
    if not isinstance(entry, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", entry):
        raise ValueError(f"invalid StableHLO entry name: {entry!r}")

    ordered = dependency_order(result)
    inputs = _graph_inputs(ordered).values()
    values = {node: f"%arg{i}" for i, node in enumerate(inputs)}
    args = ", ".join(f"{values[node]}: {_tensor_type(node)}" for node in inputs)
    result_type = _tensor_type(result)
    lines = ["module {", f"  func.func @{entry}({args}) -> {result_type} {{"]

    for i, node in enumerate(ordered):
        if node.op == "input":
            continue
        dest = f"%v{i}"
        out = _tensor_type(node)
        if node.op == "matmul":
            lhs, rhs = node.inputs
            lines.append(
                f'    {dest} = "stablehlo.dot_general"({values[lhs]}, {values[rhs]}) '
                '{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], '
                'rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], '
                'rhs_contracting_dimensions = [0]>, '
                'precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} '
                f": ({_tensor_type(lhs)}, {_tensor_type(rhs)}) -> {out}"
            )
        elif node.op == "add_bias":
            matrix, bias = node.inputs
            raised = f"{dest}_bias"
            lines.extend((
                f'    {raised} = "stablehlo.broadcast_in_dim"({values[bias]}) '
                f"{{broadcast_dimensions = array<i64: 1>}} : ({_tensor_type(bias)}) -> {out}",
                f'    {dest} = "stablehlo.add"({values[matrix]}, {raised}) : ({out}, {out}) -> {out}',
            ))
        elif node.op == "relu":
            (operand,) = node.inputs
            zero = f"{dest}_zero"
            lines.extend((
                f'    {zero} = "stablehlo.constant"() {{value = dense<0.0> : {out}}} : () -> {out}',
                f'    {dest} = "stablehlo.maximum"({values[operand]}, {zero}) : ({out}, {out}) -> {out}',
            ))
        else:
            raise ValueError(f"unsupported StableHLO operation: {node.op}")
        values[node] = dest

    lines.extend((f"    return {values[result]} : {result_type}", "  }", "}"))
    return "\n".join(lines) + "\n"
