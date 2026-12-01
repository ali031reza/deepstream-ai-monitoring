FROM ghcr.io/nvidia/deepstream:9.2-triton-multiarch

ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,video

WORKDIR /workspace

ARG TENSORRT_PYTHON_VERSION=10.16.0.72

COPY requirements.txt /tmp/requirements.txt

RUN python3 -m pip install \
    --no-cache-dir \
    --break-system-packages \
    --extra-index-url https://pypi.nvidia.com \
    --only-binary=tensorrt-cu13-libs,tensorrt-cu13-bindings \
    -r /tmp/requirements.txt \
    "tensorrt-cu13==${TENSORRT_PYTHON_VERSION}"

RUN python3 - <<'PY'
import tensorrt as trt

print("TensorRT:", trt.__version__)
assert trt.__version__ == "10.16.0.72"
assert hasattr(trt, "Builder")
assert hasattr(trt, "OnnxParser")
PY

RUN ldconfig -p | grep -q 'libnvonnxparser.so.10' \
    && command -v trtexec

ENTRYPOINT []

# Development container stays alive for interactive work.
# Replace with the actual worker entry point when implemented.
CMD ["sleep", "infinity"]