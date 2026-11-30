"""Compile StableHLO with NVIDIA MLIR-TensorRT and execute its .rtexe format."""

import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory


def compile_stablehlo(source_path, output_path, *, compiler=None, dump_dir=None):
    """Compile a StableHLO MLIR file with a public @main and return its .rtexe path."""
    source = Path(source_path).expanduser().resolve(strict=True)
    output = Path(output_path).expanduser().absolute()
    if not source.is_file():
        raise ValueError(f"Expected a StableHLO source file: {source}")
    if output.suffix != ".rtexe" or output.resolve() == source:
        raise ValueError("Choose a separate output path ending in .rtexe")

    executable = compiler or os.environ.get("MTRT_COMPILER") or "mlir-tensorrt-compiler"
    command = shutil.which(os.path.expanduser(os.fspath(executable)))
    if command is None:
        raise FileNotFoundError(f"Cannot find executable compiler: {executable}")
    options = ["--input=stablehlo", "--host-target=executor", "--entrypoint=main"]
    if dump_dir is not None:
        dump = Path(dump_dir).expanduser().absolute()
        dump.mkdir(parents=True, exist_ok=True)
        if any(dump.iterdir()):
            raise FileExistsError(f"Choose an empty directory for compiler IR dumps: {dump}")
        options.extend((f"--dump-dir={dump}", "--mlir-elide-elementsattrs-if-larger=64"))

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mtrt-", dir=output.parent) as tmp:
        staging = Path(tmp) / output.name
        subprocess.run([command, str(source), *options, "-o", str(staging)], check=True)
        if not staging.is_file() or not staging.stat().st_size:
            raise RuntimeError("MLIR-TensorRT did not produce an executor artifact")
        staging.replace(output)
    return output


_TENSORRT_OP = re.compile(
    r'^\s*(?:%[^=\n]*=\s*)?"?tensorrt\.(matrix_multiply|element_wise|activation)(?=["(\s])',
    re.MULTILINE,
)


def find_tensorrt_ir(dump_dir):
    """Find a compiler IR dump with TensorRT matmul and as many epilogue ops as possible."""
    best_path, best_score = None, (0, 0)
    for path in sorted(Path(dump_dir).rglob("*.mlir")):
        ops = _TENSORRT_OP.findall(path.read_text(encoding="utf-8", errors="replace"))
        if "matrix_multiply" not in ops:
            continue
        score = (len(set(ops)), ops.count("matrix_multiply"))
        if score > best_score:
            best_path, best_score = path, score
    return best_path


def _buffer_spec(runtime, arg, name):
    if not runtime.MemRefType.isinstance(arg):
        raise ValueError(f"{name} must be a memref")
    spec = runtime.MemRefType(arg)
    shape = tuple(spec.shape)
    if spec.dtype != runtime.ScalarTypeCode.f32 or any(dim <= 0 for dim in shape):
        raise ValueError(f"{name} must have static positive dimensions and float32 elements")
    if spec.address_space not in (runtime.PointerType.host, runtime.PointerType.device):
        raise ValueError(f"Unsupported memory space for {name}: {spec.address_space}")
    return shape, spec.address_space == runtime.PointerType.device


def run_executable(path, *inputs, device=0):
    """Run @main of a trusted .rtexe and return its single float32 result as a NumPy array."""
    import numpy as np

    try:
        import mlir_tensorrt.runtime.api as runtime
    except (ImportError, OSError) as exc:
        raise RuntimeError("Install the matching NVIDIA MLIR-TensorRT runtime wheel") from exc

    executable = runtime.Executable(Path(path).expanduser().read_bytes())
    signature = executable.get_signature("main")
    count = signature.get_num_input_args()
    if len(inputs) != count:
        raise ValueError(f"@main requires {count} inputs, got {len(inputs)}")
    outputs = signature.get_num_output_args()
    results = signature.get_num_results()
    if (outputs, results) == (1, 0):
        output_type = signature.get_arg(count)
        supply_output = True
    elif (outputs, results) == (0, 1):
        output_type = signature.get_result(0)
        supply_output = False
    elif (outputs, results) == (1, 1) and signature.get_num_args() == count:
        # ABI v1 counts the same output twice. undef=[0] needs a caller buffer.
        output_type = signature.get_result(0)
        supply_output = "undef=[1]" not in str(signature)
    else:
        raise ValueError(f"This runner requires one @main output: {signature}")
    output_shape, output_on_device = _buffer_spec(runtime, output_type, "output")

    arrays, locations = [], []
    for index, input_value in enumerate(inputs):
        shape, on_device = _buffer_spec(runtime, signature.get_arg(index), f"input {index}")
        array = np.asarray(input_value)
        if array.shape != shape or array.dtype != np.float32:
            raise ValueError(f"Input {index} requires a float32 array of shape {shape}")
        arrays.append(array if array.flags.c_contiguous else np.ascontiguousarray(array))
        locations.append(on_device)

    client = runtime.RuntimeClient()
    devices = client.get_devices()
    if not 0 <= device < len(devices):
        raise ValueError(f"CUDA device {device} is unavailable ({len(devices)} visible)")
    gpu = devices[device]
    stream = gpu.stream
    options = runtime.RuntimeSessionOptions(num_devices=1, device_id=device)
    session = runtime.RuntimeSession(client, options, executable)

    runtime_inputs = []
    try:
        for array, on_device in zip(arrays, locations):
            buffer = client.create_memref(array.data, device=gpu if on_device else None, stream=stream)
            runtime_inputs.append(buffer)

        if supply_output:
            output = client.create_memref(
                shape=list(output_shape), dtype=runtime.ScalarTypeCode.f32,
                device=gpu if output_on_device else None, stream=stream,
            )
            session.execute_function("main", in_args=runtime_inputs, out_args=[output], stream=stream)
        else:
            (output,) = session.execute_function("main", in_args=runtime_inputs, stream=stream)
        host_output = client.copy_to_host(output, stream=stream) if output_on_device else output
    finally:
        stream.sync()

    return np.array(host_output, copy=True)
