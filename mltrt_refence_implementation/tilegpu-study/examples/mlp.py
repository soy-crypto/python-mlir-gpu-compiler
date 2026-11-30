"""Build a two-layer MLP and inspect its execution plans without a GPU."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/gputoy"))
from gputoy import Tensor, make_plan, relu


def build_mlp():
    x = Tensor("x", (8, 16))       # Eight examples, each with 16 features.
    w1 = Tensor("w1", (16, 32))
    b1 = Tensor("b1", (32,))
    w2 = Tensor("w2", (32, 8))
    b2 = Tensor("b2", (8,))

    hidden = relu(x @ w1 + b1)
    output = relu(hidden @ w2 + b2)
    return output


if __name__ == "__main__":
    output = build_mlp()
    print("Layer 1: (8, 16) @ (16, 32) + bias -> ReLU -> (8, 32)")
    print("Layer 2: (8, 32) @ (32, 8) + bias -> ReLU ->", output.shape)
    for backend in ("tilegpu", "auto"):
        print(f"\nExecution plan with backend={backend!r}:")
        for step in make_plan(output, backend=backend)["steps"]:
            operations = ", ".join(op["op"] for op in step["ops"])
            print(f"  {step['backend']}: {operations}")
