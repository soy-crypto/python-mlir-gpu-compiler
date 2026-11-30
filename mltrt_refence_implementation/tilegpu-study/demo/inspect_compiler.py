"""Follow a single Python expression from its MLIR to a two-step host plan."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/gputoy"))
from gputoy import Tensor, make_plan, relu
from gputoy.codegen import emit_ir


def main():
    a = Tensor("a", (16, 32))
    b = Tensor("b", (32, 8))
    bias = Tensor("bias", (8,))
    result = relu(a @ b + bias)

    print(emit_ir(result))
    # TensorRT supports ReLU too. Keeping ReLU outside this engine makes the
    # handoff between the engine and the generated GPU kernel visible.
    plan = make_plan(result, fallback_ops=("relu",))
    print("\nExecution order:")
    for step in plan["steps"]:
        operations = ", ".join(op["op"] for op in step["ops"])
        inputs = ", ".join(step["inputs"])
        outputs = ", ".join(step["outputs"])
        print(f"  {step['backend']}: {operations} ({inputs}) -> {outputs}")


if __name__ == "__main__":
    main()
