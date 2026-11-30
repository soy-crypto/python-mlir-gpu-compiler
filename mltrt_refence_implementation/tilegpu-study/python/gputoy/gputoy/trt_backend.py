"""Build and execute a static float32 TensorRT region on one CUDA device."""

from dataclasses import dataclass
from pathlib import Path


def _tensorrt():
    try:
        import tensorrt as trt
    except ImportError as exc:
        raise RuntimeError("The TensorRT backend requires the NVIDIA TensorRT Python package (10+).") from exc
    if int(trt.__version__.split(".", 1)[0]) < 10:
        raise RuntimeError(f"TensorRT 10+ is required, found {trt.__version__}")
    return trt


def _require(value, description):
    if value is None:
        raise RuntimeError(f"TensorRT failed to {description}; see its diagnostic log")
    return value


def build_engine(step, shapes, directory):
    """Compile the operations in dependency order and save one serialized engine."""
    trt = _tensorrt()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = _require(builder.create_network(0), "create the network")
    config = _require(builder.create_builder_config(), "create the builder configuration")
    config.clear_flag(trt.BuilderFlag.TF32)
    linear = 1 << int(trt.TensorFormat.LINEAR)

    tensors = {}
    for name in step["inputs"]:
        tensor = _require(network.add_input(name, trt.float32, tuple(shapes[name])), f"add input {name}")
        tensor.allowed_formats = linear
        tensors[name] = tensor

    for op in step["ops"]:
        args = [tensors[name] for name in op["inputs"]]
        result = op["output"]
        if op["op"] == "matmul":
            no_transpose = trt.MatrixOperation.NONE
            layer = network.add_matrix_multiply(args[0], no_transpose, args[1], no_transpose)
        elif op["op"] == "add_bias":
            # TensorRT broadcasts dimensions of size one between equal-rank tensors.
            # Represent column bias[N] as [1,N] without moving its data.
            matrix, bias = args
            shuffle = _require(network.add_shuffle(bias), f"reshape the bias for {result}")
            shuffle.reshape_dims = (1, shapes[op["inputs"][1]][0])
            layer = network.add_elementwise(matrix, shuffle.get_output(0), trt.ElementWiseOperation.SUM)
        elif op["op"] == "relu":
            layer = network.add_activation(args[0], trt.ActivationType.RELU)
        else:
            raise ValueError(f"Unsupported TensorRT operation: {op['op']}")
        layer = _require(layer, f"add {op['op']} for {result}")
        tensor = _require(layer.get_output(0), f"get output {result}")
        tensor.name = result
        tensors[result] = tensor

    for name in step["outputs"]:
        tensor = tensors[name]
        network.mark_output(tensor)
        tensor.allowed_formats = linear

    serialized = _require(builder.build_serialized_network(network, config), f"build region {step['id']}")
    filename = f"{step['id']}.plan"
    (Path(directory) / filename).write_bytes(bytes(serialized))
    return filename


@dataclass
class LoadedEngine:
    """The execution context depends on all three of its owners staying alive."""
    logger: object
    runtime: object
    engine: object
    context: object

    def close(self):
        """Release native objects in dependency order after the stream finishes."""
        self.context = None
        self.engine = None
        self.runtime = None
        self.logger = None

    def __del__(self):
        self.close()


def load_engine(path):
    """Load a trusted engine built for the current TensorRT and GPU setup."""
    trt = _tensorrt()
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = _require(runtime.deserialize_cuda_engine(Path(path).read_bytes()), f"load {path}")
    context = _require(engine.create_execution_context(), "create an execution context")
    return LoadedEngine(logger, runtime, engine, context)


def run_engine(loaded, step, shapes, buffers, stream):
    """Enqueue work; the caller keeps buffers and context alive through stream completion."""
    trt = _tensorrt()
    engine = loaded.engine
    inputs = set(step["inputs"])
    outputs = set(step["outputs"])
    names = {engine.get_tensor_name(i) for i in range(engine.num_io_tensors)}
    if names != inputs | outputs:
        raise ValueError(f"TensorRT engine I/O differs from the plan for {step['id']}")

    for name in step["inputs"] + step["outputs"]:
        buffer = buffers[name]
        shape = tuple(shapes[name])
        expected_mode = trt.TensorIOMode.INPUT if name in inputs else trt.TensorIOMode.OUTPUT
        if (engine.get_tensor_mode(name) != expected_mode
                or tuple(engine.get_tensor_shape(name)) != shape
                or engine.get_tensor_dtype(name) != trt.float32
                or engine.get_tensor_format(name) != trt.TensorFormat.LINEAR
                or engine.get_tensor_location(name) != trt.TensorLocation.DEVICE):
            raise ValueError(f"Unexpected TensorRT binding for {name}")
        if tuple(buffer.shape) != shape or buffer.dtype.name != "float32" or not buffer.flags.c_contiguous:
            raise ValueError(f"{name} requires a contiguous float32 device buffer of shape {shape}")
        ptr = int(buffer.data.ptr)
        if ptr % 256:
            raise ValueError(f"{name} requires a 256-byte aligned device buffer")
        if not loaded.context.set_tensor_address(name, ptr):
            raise RuntimeError(f"TensorRT could not bind {name}")
    if not loaded.context.execute_async_v3(stream_handle=int(stream.ptr)):
        raise RuntimeError(f"TensorRT could not enqueue {step['id']}")
