import os
import time
import uuid
import threading
import subprocess

from concurrent import futures

import grpc

from src.proto import worker_control_pb2
from src.proto import worker_control_pb2_grpc


WORKER_ID = "server-1-gpu-0"
CONTAINER = "ai-monitoring-deepstream-worker-0"
INFER_CONFIG = "/tmp/config_infer_yolo11n.txt"
GRPC_ADDRESS = "127.0.0.1:50051"

DOCKER = ["sudo", "-n", "docker"]


# Run the pipeline inside Docker while its lease is valid.
PIPELINE_WRAPPER = """
lease_file="$1"
deadline="$2"
shift 2

printf '%s\\n' "$deadline" > "$lease_file"

"$@" &
child=$!

cleanup() {
    kill -INT "$child" 2>/dev/null || true
    sleep 1
    kill -KILL "$child" 2>/dev/null || true
    wait "$child" 2>/dev/null || true
    rm -f "$lease_file"
}

trap cleanup EXIT
trap 'exit 0' INT TERM

while kill -0 "$child" 2>/dev/null; do
    deadline=$(cat "$lease_file" 2>/dev/null || echo 0)

    if [ "$(date +%s)" -ge "$deadline" ]; then
        echo "Camera assignment lease expired"
        exit 0
    fi

    sleep 1
done

wait "$child"
"""


class WorkerControlAgent(
    worker_control_pb2_grpc.WorkerControlServicer
):

    def __init__(self):
        self.process = None
        self.lease_file = None
        self.command_id = None
        self.config_bytes = None
        self.config_version = 0
        self.assignment_epoch = 0
        self.ready = threading.Event()

    def pipeline_running(self):
        return (
            self.process is not None
            and self.process.poll() is None
        )

    def update_lease(self, deadline):

        subprocess.run(
            DOCKER + [
                "exec", CONTAINER,
                "sh", "-c",
                'test -f "$1" && '
                'printf "%s\\n" "$2" > "$1.tmp" && '
                'mv "$1.tmp" "$1"',
                "sh",
                self.lease_file,
                str(deadline)
            ],
            check=True,
            timeout=5
        )

    def read_pipeline_output(self, process):

        for line in process.stdout:

            if "[PIPELINE_READY]" in line and process is self.process:
                self.ready.set()

            if (
                "[EVENT_CAPTURED]" in line
                or "[EVENT_SPOOLED]" in line
                or "[SPOOL_FATAL]" in line
                or "[PIPELINE_ERROR]" in line
                or "[FATAL]" in line
                or "lease expired" in line
            ):
                print(line.strip(), flush=True)

    def ensure_capture_binary(self):
        """Build the GStreamer event-capture app inside the existing DeepStream container."""
        result = subprocess.run(
            DOCKER + [
                "exec", CONTAINER,
                "make", "-C",
                "/workspace/deploy/docker/deepstream",
                "event_capture_worker",
            ],
            check=True,
            timeout=180,
            capture_output=True,
            text=True,
        )
        if result.stdout:
            print(result.stdout.strip(), flush=True)
        if result.stderr:
            print(result.stderr.strip(), flush=True)

    def start_pipeline(self, config, deadline):

        secret_ref = config.rtsp_secret_ref

        if not secret_ref.startswith("env:"):
            raise ValueError("Unsupported RTSP secret reference")

        env_name = secret_ref.removeprefix("env:")
        rtsp_url = os.environ.get(env_name)

        if not rtsp_url:
            raise ValueError(f"Missing environment variable: {env_name}")

        width = config.source.width
        height = config.source.height
        fps = int(config.inference.target_fps)

        if len(config.enabled_model_ids) != 1:
            raise ValueError("Event capture currently supports one enabled model")

        model_id = config.enabled_model_ids[0]
        model_version = os.environ.get("MODEL_1_VERSION", "1")
        source_session_id = "session_" + uuid.uuid4().hex

        self.ready.clear()

        # Build incrementally inside the already-running DeepStream container.
        # This avoids rebuilding the large NVIDIA image for a source-only change.
        self.ensure_capture_binary()

        self.lease_file = (
            "/tmp/ai-camera-"
            + uuid.uuid4().hex
            + ".lease"
        )

        capture_binary = (
            "/workspace/deploy/docker/deepstream/build/event_capture_worker"
        )

        pipeline = [
            capture_binary,
            "--rtsp-url", rtsp_url,
            "--config", INFER_CONFIG,
            "--camera-id", config.camera_id,
            "--worker-id", WORKER_ID,
            "--source-session-id", source_session_id,
            "--model-id", model_id,
            "--model-version", model_version,
            "--assignment-epoch", str(config.assignment.assignment_epoch),
            "--config-version", str(config.config_version),
            "--width", str(width),
            "--height", str(height),
            "--fps", str(fps),
            "--spool-dir", os.environ.get(
                "EVENT_SPOOL_DIR",
                "/workspace/var/event-spool"
            ),
        ]

        self.process = subprocess.Popen(
            DOCKER + [
                "exec", "-i", CONTAINER,
                "bash", "-c", PIPELINE_WRAPPER,
                "bash", self.lease_file, str(deadline)
            ] + pipeline,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        threading.Thread(
            target=self.read_pipeline_output,
            args=(self.process,),
            daemon=True
        ).start()

        startup_deadline = time.monotonic() + 25

        while time.monotonic() < startup_deadline:

            if not self.pipeline_running():
                raise RuntimeError("DeepStream pipeline exited")

            if self.ready.wait(timeout=0.2):
                print(
                    "DeepStream pipeline receiving frames",
                    flush=True
                )
                return

        self.update_lease(0)
        raise RuntimeError("Pipeline startup timeout")

    def ApplyCameraConfig(self, request, context):

        config = request.config

        response = worker_control_pb2.ApplyCameraConfigResponse(
            command_id=request.command_id,
            camera_id=config.camera_id,
            applied_config_version=self.config_version,
            assignment_epoch=self.assignment_epoch,
            success=False
        )

        try:

            if not request.command_id:
                raise ValueError("Missing command ID")

            if config.camera_id != "camera_01":
                raise ValueError("Unsupported camera")

            if config.assignment.worker_id != WORKER_ID:
                raise ValueError("Incorrect worker assignment")

            if config.config_version < 1:
                raise ValueError("Invalid configuration version")

            if config.config_version < self.config_version:
                raise ValueError("Stale configuration version")

            if config.assignment.assignment_epoch < 1:
                raise ValueError("Invalid assignment epoch")

            if (
                config.assignment.assignment_epoch
                < self.assignment_epoch
            ):
                raise ValueError("Stale assignment epoch")

            if not request.HasField("lease_expires_at"):
                raise ValueError("Missing assignment lease")

            deadline = request.lease_expires_at.seconds

            if deadline <= time.time():
                raise ValueError("Expired assignment lease")

            if not config.camera_enabled:
                raise ValueError("Camera disabling not implemented yet")

            if list(config.enabled_model_ids) != ["model_1"]:
                raise ValueError("Only model_1 is supported")

            if config.source.codec.lower() != "h264":
                raise ValueError("Only H264 is supported")

            if config.inference.mode != "full_frame":
                raise ValueError("Unsupported inference mode")

            fps = config.inference.target_fps

            if not 0 < fps <= config.source.source_fps:
                raise ValueError("Invalid inference FPS")

            if not fps.is_integer():
                raise ValueError("Only integer FPS supported")

            config_bytes = config.SerializeToString(
                deterministic=True
            )

            if self.pipeline_running():

                if (
                    request.command_id != self.command_id
                    or config_bytes != self.config_bytes
                    or not self.ready.is_set()
                ):
                    raise RuntimeError(
                        "Live reconfiguration not implemented yet"
                    )

                self.update_lease(deadline)

            else:

                self.start_pipeline(config, deadline)

            self.command_id = request.command_id
            self.config_bytes = config_bytes

            self.config_version = config.config_version
            self.assignment_epoch = (
                config.assignment.assignment_epoch
            )

            response.applied_config_version = self.config_version
            response.assignment_epoch = self.assignment_epoch
            response.success = True

            print(
                f"Configuration applied: {config.camera_id} | "
                f"version={self.config_version} | "
                f"epoch={self.assignment_epoch} | "
                f"target_fps={fps}",
                flush=True
            )

        except Exception as error:

            response.error_message = str(error)

            print(
                f"Configuration rejected: {error}",
                flush=True
            )

        return response

    def stop(self):

        if self.pipeline_running():
            self.update_lease(0)


def main():

    agent = WorkerControlAgent()

    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=1)
    )

    worker_control_pb2_grpc.add_WorkerControlServicer_to_server(
        agent,
        server
    )

    if server.add_insecure_port(GRPC_ADDRESS) == 0:
        raise RuntimeError("Could not bind gRPC server")

    server.start()

    print("DeepStream Worker Agent started", flush=True)
    print(f"Worker ID: {WORKER_ID}", flush=True)
    print(f"Listening on: {GRPC_ADDRESS}", flush=True)

    try:
        server.wait_for_termination()

    except KeyboardInterrupt:
        server.stop(0).wait()
        agent.stop()
        print("Worker Agent stopped")


if __name__ == "__main__":
    main()
