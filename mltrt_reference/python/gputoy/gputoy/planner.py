"""Partition a static f32 graph and record which values cross backend boundaries."""

from collections import defaultdict

from .codegen import dependency_order


SUPPORTED_OPS = frozenset({"matmul", "add_bias", "relu"})


def _aligned_gemm(node, tile):
    a, b = node.inputs
    m, k = a.shape
    n = b.shape[1]
    return all(dim % tile == 0 for dim in (m, k, n))


def _backend_for(node, backend, fallback_ops, tile):
    if node.op not in SUPPORTED_OPS:
        raise ValueError(f"unsupported operation: {node.op}")
    # TensorRT 10 supports up to eight dimensions. The standalone ReLU
    # kernel flattens its input and can also handle a higher rank.
    if backend == "auto" and node.op not in fallback_ops and len(node.shape) <= 8:
        return "tensorrt"
    if node.op == "matmul":
        if backend == "cublas":
            return "cublas"
        if not _aligned_gemm(node, tile):
            if backend == "auto":
                return "cublas"
            raise ValueError(f"TileGPU tile {tile} must divide M, K and N for GEMM")
    return "tilegpu"


def _is_fusible(chain, users):
    if [n.op for n in chain] != ["matmul", "add_bias", "relu"]:
        return False
    product, addition, activation = chain
    return (addition.inputs[0] is product and activation.inputs[0] is addition
            and len(users[product]) == 1 and len(users[addition]) == 1)


def _step_for_region(region, backend, step_id, ids, users, result):
    """List the buffers this group reads from, or supplies to, the rest of the graph."""
    members = set(region)
    inputs = []
    outputs = []
    operations = []
    for node in region:
        operand_ids = []
        for operand in node.inputs:
            value_id = ids[operand]
            operand_ids.append(value_id)
            # Repeated operands (A @ A) use one buffer, but two op arguments.
            if operand not in members and value_id not in inputs:
                inputs.append(value_id)

        used_by_later_step = any(user not in members for user in users[node])
        if node is result or used_by_later_step:
            outputs.append(ids[node])

        operations.append({"op": node.op, "inputs": operand_ids, "output": ids[node]})

    return {"id": step_id, "backend": backend, "inputs": inputs,
            "outputs": outputs, "ops": operations}


def make_plan(result, backend="auto", tile=8, fallback_ops=()):
    """Return a JSON-serializable execution plan for one graph result.

    'auto' groups consecutive TensorRT operations in topological order. Use
    fallback_ops=('relu',) to deliberately keep ReLU outside each engine.
    An excluded GEMM with a partial tile goes to cuBLAS. 'tilegpu' forces
    native kernels and rejects partial GEMM tiles. 'cublas' sends GEMMs to
    the library and leaves elementwise operations to native kernels.

    Partitioning preserves the existing topological order. It does not reorder
    independent branches or estimate costs. The native backend can fuse one
    adjacent single-use matmul, column-bias, ReLU chain.
    """
    if backend not in ("auto", "tilegpu", "cublas"):
        raise ValueError(f"unknown backend: {backend}")
    if type(tile) is not int or not 1 <= tile <= 32:
        raise ValueError("tile must be an integer from 1 through 32")
    if isinstance(fallback_ops, str):
        fallback_ops = (fallback_ops,)
    fallback_ops = frozenset(fallback_ops)
    unknown = fallback_ops - SUPPORTED_OPS
    if unknown:
        raise ValueError(f"unknown fallback operations: {sorted(unknown)}")
    if fallback_ops and backend != "auto":
        raise ValueError("fallback_ops is a partition policy for the auto backend")

    nodes = dependency_order(result)
    ids = {node: f"v{i}" for i, node in enumerate(nodes)}
    inputs = {}
    users = defaultdict(list)
    operations = []
    targets = []
    for node in nodes:
        if not node.shape:
            raise ValueError("rank-zero tensors are unsupported by the runtime")
        if node.op == "input":
            if not isinstance(node.name, str) or not node.name:
                raise ValueError("each graph input needs a nonempty string name")
            if node.name in inputs:
                raise ValueError(f"distinct graph inputs share the name {node.name!r}")
            inputs[node.name] = ids[node]
        else:
            operations.append(node)
            targets.append(_backend_for(node, backend, fallback_ops, tile))
            for operand in node.inputs:
                users[operand].append(node)

    steps = []
    start = 0
    while start < len(operations):
        target = targets[start]
        end = start + 1
        if target == "tensorrt":
            while end < len(operations) and targets[end] == target:
                end += 1
        elif (targets[start:start + 3] == ["tilegpu"] * 3
              and _is_fusible(operations[start:start + 3], users)):
            end = start + 3

        region = operations[start:end]
        step = _step_for_region(region, target, f"s{len(steps)}", ids, users, result)
        steps.append(step)
        start = end

    return {
        "version": 1,
        "inputs": inputs,
        "output": ids[result],
        "shapes": {ids[node]: list(node.shape) for node in nodes},
        "steps": steps,
    }
