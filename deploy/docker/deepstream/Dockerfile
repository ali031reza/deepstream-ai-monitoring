FROM ghcr.io/nvidia/deepstream:9.2-triton-multiarch

ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,video

WORKDIR /workspace

ARG TENSORRT_PYTHON_VERSION=10.16.0.72

COPY requirements.txt /tmp/requirements.txt

# Install application dependencies first.
# Keep this separate from TensorRT so successful layers are cached.
RUN python3 -m pip install \
    --no-cache-dir \
    --break-system-packages \
    --timeout 300 \
    --retries 10 \
    -r /tmp/requirements.txt

# Install NVIDIA TensorRT Python bindings.
RUN python3 -m pip install \
    --no-cache-dir \
    --break-system-packages \
    --timeout 300 \
    --retries 10 \
    --extra-index-url https://pypi.nvidia.com \
    --only-binary=tensorrt-cu13-libs,tensorrt-cu13-bindings \
    "tensorrt-cu13==${TENSORRT_PYTHON_VERSION}"

# Verify TensorRT installation.
RUN python3 - <<'PY'
import tensorrt as trt

print("TensorRT:", trt.__version__)

assert trt.__version__ == "10.16.0.72"
assert hasattr(trt, "Builder")
assert hasattr(trt, "OnnxParser")
PY

# Verify TensorRT ONNX parser and executable.
RUN ldconfig -p | grep -q 'libnvonnxparser.so.10' \
    && command -v trtexec

ENTRYPOINT []

# Development container stays alive for interactive work.
CMD ["sleep", "infinity"]
