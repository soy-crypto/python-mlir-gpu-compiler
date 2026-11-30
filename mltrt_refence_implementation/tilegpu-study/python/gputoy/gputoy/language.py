"""Python operations for building a symbolic f32 tensor graph."""


class Tensor:
    """Describe a value and remember which operation produced it."""

    def __init__(self, name, shape, dtype="f32", *, op="input", inputs=()):
        self.name = name
        self.shape = tuple(shape)
        self.dtype = dtype
        self.op = op
        self.inputs = tuple(inputs)

        if dtype != "f32":
            raise ValueError(f"expected f32, got {dtype}")
        if any(type(dim) is not int or dim <= 0 for dim in self.shape):
            raise ValueError(f"expected positive integer dimensions, got {self.shape}")

    def __matmul__(self, other):
        """Let a @ b build the same graph as matmul(a, b)."""
        if not isinstance(other, Tensor):
            return NotImplemented
        return matmul(self, other)

    def __add__(self, other):
        """Interpret matrix + bias as a per-column bias addition."""
        if not isinstance(other, Tensor):
            return NotImplemented
        return add_bias(self, other)


def matmul(a, b):
    """Record (M, K) @ (K, N) with result shape (M, N)."""
    if len(a.shape) != 2 or len(b.shape) != 2:
        raise ValueError(f"matmul expects two matrices, got {a.shape} and {b.shape}")

    rows, inner = a.shape
    other_inner, columns = b.shape
    if inner != other_inner:
        raise ValueError(f"matmul inner dimensions differ: {inner} and {other_inner}")

    return Tensor(None, (rows, columns), a.dtype, op="matmul", inputs=(a, b))


def add_bias(matrix, bias):
    """Record the addition of bias[j] to each matrix element at (i, j)."""
    if len(matrix.shape) != 2:
        raise ValueError(f"add_bias expects a matrix, got {matrix.shape}")
    columns = matrix.shape[1]
    if bias.shape != (columns,):
        raise ValueError(f"expected bias shape ({columns},), got {bias.shape}")

    return Tensor(None, matrix.shape, matrix.dtype, op="add_bias", inputs=(matrix, bias))


def relu(x):
    """Record an elementwise ReLU with the same shape as its input."""
    return Tensor(None, x.shape, x.dtype, op="relu", inputs=(x,))
