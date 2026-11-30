"""Run with PYTHONPATH=python/gputoy python3 -m unittest discover -s python/gputoy/test."""
import json
import unittest

from gputoy.language import Tensor, matmul, relu
from gputoy.planner import make_plan


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.a = Tensor("A", (16, 8))
        self.b = Tensor("B", (8, 16))
        self.bias = Tensor("bias", (16,))
        self.product = matmul(self.a, self.b)
        self.activation = relu(self.product + self.bias)

    def test_pair_of_engines_keeps_shared_intermediate_across_fallback(self):
        result = matmul(self.activation, self.product)
        plan = make_plan(result, fallback_ops=("relu",))
        first, fallback, last = plan["steps"]
        self.assertEqual([step["backend"] for step in plan["steps"]],
                         ["tensorrt", "tilegpu", "tensorrt"])
        raw, biased = first["outputs"]
        self.assertEqual(first["ops"][1]["inputs"], [raw, plan["inputs"]["bias"]])
        self.assertEqual(fallback["inputs"], [biased])
        self.assertEqual(last["inputs"], [fallback["outputs"][0], raw])
        self.assertEqual(last["outputs"], [plan["output"]])
        self.assertEqual(json.loads(json.dumps(plan)), make_plan(result, fallback_ops="relu"))

    def test_plain_and_fused_plans(self):
        for backend, implementation in (("auto", "tensorrt"), ("tilegpu", "tilegpu")):
            plan = make_plan(self.activation, backend=backend)
            self.assertEqual(len(plan["steps"]), 1)
            step = plan["steps"][0]
            self.assertEqual(step["backend"], implementation)
            self.assertEqual([op["op"] for op in step["ops"]], ["matmul", "add_bias", "relu"])
            self.assertEqual(step["inputs"], [plan["inputs"][x] for x in ("A", "B", "bias")])
            self.assertEqual(step["outputs"], [plan["output"]])

    def test_custom_fusion_keeps_raw_product_when_it_has_another_consumer(self):
        result = matmul(self.activation, self.product)
        plan = make_plan(result, backend="tilegpu")
        self.assertEqual([len(step["ops"]) for step in plan["steps"]], [1, 1, 1, 1])
        product = plan["steps"][0]["outputs"][0]
        self.assertIn(product, plan["steps"][-1]["inputs"])

    def test_partial_k_tile_can_go_to_cublas(self):
        product = matmul(Tensor("A", (16, 9)), Tensor("B", (9, 16)))
        with self.assertRaisesRegex(ValueError, "must divide"):
            make_plan(product, backend="tilegpu")
        self.assertEqual(make_plan(product, fallback_ops=["matmul"])["steps"][0]["backend"], "cublas")
        plan = make_plan(relu(product), backend="cublas")
        self.assertEqual([step["backend"] for step in plan["steps"]], ["cublas", "tilegpu"])

    def test_repeated_operand_is_one_input_but_two_op_arguments(self):
        a = Tensor("A", (8, 8))
        plan = make_plan(matmul(a, a))
        step = plan["steps"][0]
        self.assertEqual(step["inputs"], [plan["inputs"]["A"]])
        self.assertEqual(step["ops"][0]["inputs"], step["inputs"] * 2)

    def test_identity_result_and_input_name_collision(self):
        plan = make_plan(self.a)
        self.assertEqual(plan["steps"], [])
        self.assertEqual(plan["inputs"]["A"], plan["output"])
        with self.assertRaisesRegex(ValueError, "share the name"):
            make_plan(matmul(self.a, Tensor("A", (8, 16))))

    def test_rank_zero_values_cannot_be_dispatched(self):
        with self.assertRaisesRegex(ValueError, "rank-zero"):
            make_plan(relu(Tensor("scalar", ())))

    def test_high_rank_relu_uses_flattened_fallback(self):
        x = Tensor("x", (1,) * 9)
        plan = make_plan(relu(x))
        self.assertEqual(plan["steps"][0]["backend"], "tilegpu")

    def test_invalid_policy(self):
        with self.assertRaisesRegex(ValueError, "unknown fallback"):
            make_plan(self.product, fallback_ops=["multiply"])
        with self.assertRaisesRegex(ValueError, "1 through 32"):
            make_plan(self.product, tile=64)
        with self.assertRaisesRegex(ValueError, "auto backend"):
            make_plan(self.product, backend="cublas", fallback_ops=["relu"])


if __name__ == "__main__":
    unittest.main()
