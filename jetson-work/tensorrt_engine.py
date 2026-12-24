"""Run a fixed-shape Apollo TensorRT 10 engine on the Jetson."""

from contextlib import ExitStack
import ctypes
from math import prod
from pathlib import Path

import numpy as np
import tensorrt as trt


HOST_TO_DEVICE = 1
DEVICE_TO_HOST = 2
OUTPUT_NAMES = ("candidates", "heatmap")


class _CudaRuntime:
    def __init__(self):
        try:
            self.library = ctypes.CDLL("libcudart.so.12")
        except OSError as error:
            raise RuntimeError(f"Could not load the CUDA 12 runtime. {error}") from error

        pointer = ctypes.c_void_p
        pointer_result = ctypes.POINTER(pointer)
        signatures = {
            "cudaMalloc": (pointer_result, ctypes.c_size_t),
            "cudaFree": (pointer,),
            "cudaStreamCreate": (pointer_result,),
            "cudaStreamDestroy": (pointer,),
            "cudaStreamSynchronize": (pointer,),
            "cudaMemcpyAsync": (pointer, pointer, ctypes.c_size_t, ctypes.c_int, pointer),
        }
        for name, signature in signatures.items():
            function = getattr(self.library, name)
            function.argtypes = signature
            function.restype = ctypes.c_int
        self.library.cudaGetErrorString.argtypes = (ctypes.c_int,)
        self.library.cudaGetErrorString.restype = ctypes.c_char_p

    def call(self, name, *args):
        status = getattr(self.library, name)(*args)
        if status != 0:
            message = self.library.cudaGetErrorString(status)
            reason = message.decode(errors="replace") if message else "unknown error"
            raise RuntimeError(f"{name} failed with CUDA error {status}. {reason}")


class TensorRTEngine:
    """Run one frame at a time. Output arrays are reused by the next call."""

    def __init__(self, path):
        self._cuda = _CudaRuntime()
        self._logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._logger)
        self._engine = self._runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self._engine is None:
            raise RuntimeError(f"TensorRT could not deserialize {path}")

        names = tuple(self._engine.get_tensor_name(i) for i in range(self._engine.num_io_tensors))
        if set(names) != {"images", *OUTPUT_NAMES} or len(names) != 3:
            raise ValueError(f"Expected the images input and candidates and heatmap outputs. Found {names}")
        if self._engine.get_tensor_mode("images") != trt.TensorIOMode.INPUT or any(
            self._engine.get_tensor_mode(name) != trt.TensorIOMode.OUTPUT for name in OUTPUT_NAMES
        ):
            raise ValueError("The engine has incompatible input or output tensor modes")

        shapes = {name: tuple(self._engine.get_tensor_shape(name)) for name in names}
        types = {name: np.dtype(trt.nptype(self._engine.get_tensor_dtype(name))) for name in names}
        self.input_shape = shapes["images"]
        if len(self.input_shape) != 4 or self.input_shape[0] != 1 or types["images"] != np.float32:
            raise ValueError(f"Expected batch-one float32 NCHW images. Found {self.input_shape} {types['images']}")
        for name in names:
            if not shapes[name] or min(shapes[name]) <= 0:
                raise ValueError(f"Expected static positive dimensions for {name}. Found {shapes[name]}")
            if (self._engine.get_tensor_location(name) != trt.TensorLocation.DEVICE
                    or self._engine.get_tensor_format(name) != trt.TensorFormat.LINEAR):
                raise ValueError(f"Expected a linear device tensor for {name}")

        self._outputs = {name: np.empty(shapes[name], dtype=types[name]) for name in OUTPUT_NAMES}
        self._device = {}
        self._stream = ctypes.c_void_p()
        self._context = None
        with ExitStack() as resources:
            self._cuda.call("cudaStreamCreate", ctypes.byref(self._stream))
            resources.callback(self._cuda.call, "cudaStreamDestroy", self._stream)
            for name in names:
                address = ctypes.c_void_p()
                self._cuda.call("cudaMalloc", ctypes.byref(address), prod(shapes[name]) * types[name].itemsize)
                resources.callback(self._cuda.call, "cudaFree", address)
                self._device[name] = address

            resources.callback(self._release_tensorrt)
            self._context = self._engine.create_execution_context()
            if self._context is None:
                raise RuntimeError("TensorRT could not create an execution context")
            for name, address in self._device.items():
                if not self._context.set_tensor_address(name, address.value):
                    raise RuntimeError(f"TensorRT rejected the device address for {name}")
            self._resources = resources.pop_all()

    def __call__(self, images):
        if self._context is None:
            raise RuntimeError("The TensorRT engine is closed")
        images = np.asarray(images)
        if images.shape != self.input_shape or images.dtype != np.float32:
            raise ValueError(f"Expected float32 images with shape {self.input_shape}. Found {images.shape} {images.dtype}")
        images = np.ascontiguousarray(images)
        try:
            self._cuda.call("cudaMemcpyAsync", self._device["images"], images.ctypes.data,
                            images.nbytes, HOST_TO_DEVICE, self._stream)
            if not self._context.execute_async_v3(stream_handle=self._stream.value):
                raise RuntimeError("TensorRT inference failed")
            for name, output in self._outputs.items():
                self._cuda.call("cudaMemcpyAsync", output.ctypes.data, self._device[name],
                                output.nbytes, DEVICE_TO_HOST, self._stream)
        finally:
            self._cuda.call("cudaStreamSynchronize", self._stream)
        return self._outputs

    def _release_tensorrt(self):
        self._context = None
        self._engine = None
        self._runtime = None

    def close(self):
        self._resources.close()

    def __enter__(self):
        if self._context is None:
            raise RuntimeError("The TensorRT engine is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
