"""A static float32 tensor DSL and compiler for NVIDIA GPUs."""

from .language import Tensor, add_bias, matmul, relu
from .compiler import compile_program
from .planner import make_plan
from .stablehlo import emit_stablehlo

__all__ = ["Tensor", "add_bias", "matmul", "relu", "compile_program", "make_plan", "emit_stablehlo"]
