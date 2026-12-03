import os
import time
import argparse
from datetime import datetime, timezone, timedelta

import grpc
import psycopg

from psycopg.rows import dict_row
from google.protobuf.json_format import ParseDict

from src.proto import camera_config_pb2
from src.proto import worker_control_pb2
from src.proto import worker_control_pb2_grpc


# =========================================================
# Service configuration
# =========================================================

WORKER_ID = "server-1-gpu-0"

WORKER_ADDRESS = os.getenv(
    "WORKER_ADDRESS", "127.0.0.1:50051"
)

LEASE_SECONDS = 120
RPC_TIMEOUT = 30
POLL_INTERVAL = 1
MAX_RETRY_DELAY = 60


# =========================================================
# PostgreSQL connection
# =========================================================

def connect_database():

    return psycopg.connect(
        host="127.0.0.1",
        port=5432,
        dbname="ai_monitoring",
        user="ai_app",
        password=os.environ["POSTGRES_PASSWORD"],
        row_factory=dict_row,
        autocommit=True
    )


# =========================================================
# Register worker identity
# =========================================================

def register_worker(connection):

    gpu_uuid = os.environ["GPU_UUID"]

    with connection.transaction():

        connection.execute(
            """
            INSERT INTO worker_heartbeats (
                worker_id,
                gpu_uuid,
                health,
                last_seen
            )
            VALUES (%s, %s, 'unknown', '-infinity')
            ON CONFLICT (worker_id) DO NOTHING
            """,
            (WORKER_ID, gpu_uuid)
        )

        worker = connection.execute(
            """
            SELECT gpu_uuid
            FROM worker_heartbeats
            WHERE worker_id = %s
            """,
            (WORKER_ID,)
        ).fetchone()

        if worker["gpu_uuid"] != gpu_uuid:
            raise RuntimeError("Worker GPU UUID mismatch")

    print(f"Worker registered: {WORKER_ID}", flush=True)


# =========================================================
# Read and prepare the next configuration command
# =========================================================

def prepare_command(connection):

    with connection.transaction():

        command = connection.execute(
            """
            SELECT o.*, c.current_config_version
            FROM config_command_outbox o
            JOIN cameras c
              ON c.camera_id = o.camera_id
            WHERE o.status = 'pending'
              AND o.worker_id = %s
              AND o.next_retry_at <= NOW()
            ORDER BY o.created_at
            LIMIT 1
            FOR UPDATE OF o, c
            """,
            (WORKER_ID,)
        ).fetchone()

        if command is None:
            return None

        command_id = command["command_id"]

        # Never dispatch obsolete configuration versions.
        if (
            command["config_version"]
            != command["current_config_version"]
        ):
            connection.execute(
                """
                UPDATE config_command_outbox
                SET status = 'failed',
                    last_error = 'Stale configuration version'
                WHERE command_id = %s
                """,
                (command_id,)
            )

            return None

        config = ParseDict(
            command["payload"]["config"],
            camera_config_pb2.CameraConfig()
        )

        if (
            config.camera_id != command["camera_id"]
            or config.config_version != command["config_version"]
            or config.assignment.worker_id != WORKER_ID
            or config.assignment.assignment_epoch
               != command["assignment_epoch"]
        ):
            raise ValueError("Configuration identity mismatch")

        lease_expires_at = (
            datetime.now(timezone.utc)
            + timedelta(seconds=LEASE_SECONDS)
        )

        # Create or refresh the initial pending assignment.
        # Never overwrite another worker's assignment.
        assignment = connection.execute(
            """
            INSERT INTO camera_assignments (
                camera_id,
                worker_id,
                assignment_epoch,
                lease_expires_at,
                status
            )
            VALUES (%s, %s, %s, %s, 'pending')

            ON CONFLICT (camera_id) DO UPDATE
            SET lease_expires_at = EXCLUDED.lease_expires_at,
                updated_at = NOW()

            WHERE camera_assignments.worker_id =
                  EXCLUDED.worker_id
              AND camera_assignments.assignment_epoch =
                  EXCLUDED.assignment_epoch
              AND camera_assignments.status = 'pending'

            RETURNING camera_id
            """,
            (
                command["camera_id"],
                WORKER_ID,
                command["assignment_epoch"],
                lease_expires_at
            )
        ).fetchone()

        if assignment is None:
            raise RuntimeError(
                "Conflicting or already active camera assignment"
            )

        retry_delay = min(
            MAX_RETRY_DELAY,
            2 ** min(command["attempts"], 6)
        )

        # Persist the attempt before making the network call.
        connection.execute(
            """
            UPDATE config_command_outbox
            SET attempts = attempts + 1,
                next_retry_at =
                    NOW() + (%s * INTERVAL '1 second')
            WHERE command_id = %s
            """,
            (retry_delay, command_id)
        )

        return command, config, lease_expires_at


# =========================================================
# Deliver configuration using gRPC
# =========================================================

def send_configuration(stub, command, config, lease):

    request = worker_control_pb2.ApplyCameraConfigRequest(
        command_id=command["command_id"],
        config=config
    )

    request.lease_expires_at.FromDatetime(lease)

    response = stub.ApplyCameraConfig(
        request,
        timeout=RPC_TIMEOUT
    )

    if not response.success:
        raise RuntimeError(
            response.error_message or "Worker rejected configuration"
        )

    if response.command_id != command["command_id"]:
        raise RuntimeError("Acknowledgement command ID mismatch")

    if response.camera_id != command["camera_id"]:
        raise RuntimeError("Acknowledgement camera ID mismatch")

    if (
        response.applied_config_version
        != command["config_version"]
    ):
        raise RuntimeError("Applied configuration version mismatch")

    if response.assignment_epoch != command["assignment_epoch"]:
        raise RuntimeError("Assignment epoch mismatch")

    return response


# =========================================================
# Process successful acknowledgement
# =========================================================

def mark_delivered(connection, command):

    with connection.transaction():

        camera = connection.execute(
            """
            SELECT current_config_version
            FROM cameras
            WHERE camera_id = %s
            FOR UPDATE
            """,
            (command["camera_id"],)
        ).fetchone()

        if (
            camera is None
            or camera["current_config_version"]
               != command["config_version"]
        ):
            raise RuntimeError("Configuration changed during delivery")

        result = connection.execute(
            """
            UPDATE camera_assignments
            SET status = 'active',
                updated_at = NOW()
            WHERE camera_id = %s
              AND worker_id = %s
              AND assignment_epoch = %s
              AND status = 'pending'
              AND lease_expires_at > NOW()
            RETURNING camera_id
            """,
            (
                command["camera_id"],
                WORKER_ID,
                command["assignment_epoch"]
            )
        ).fetchone()

        if result is None:
            raise RuntimeError("Assignment invalid or expired")

        connection.execute(
            """
            UPDATE config_command_outbox
            SET status = 'delivered',
                delivered_at = NOW(),
                last_error = NULL
            WHERE command_id = %s
              AND status = 'pending'
            """,
            (command["command_id"],)
        )

        connection.execute(
            """
            INSERT INTO camera_assignment_history (
                camera_id,
                worker_id,
                assignment_epoch,
                status,
                reason
            )
            VALUES (%s, %s, %s, 'active', 'Initial assignment')
            """,
            (
                command["camera_id"],
                WORKER_ID,
                command["assignment_epoch"]
            )
        )

    print(
        f"Configuration delivered: {command['camera_id']}",
        flush=True
    )


# =========================================================
# Record failed delivery
# =========================================================

def mark_retry(connection, command, error):

    connection.execute(
        """
        UPDATE config_command_outbox
        SET status = 'pending',
            last_error = %s
        WHERE command_id = %s
          AND status = 'pending'
        """,
        (str(error)[:2000], command["command_id"])
    )

    print(
        f"Delivery failed: {command['camera_id']} | {error}",
        flush=True
    )


# =========================================================
# Configuration service main loop
# =========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--once",
        action="store_true",
        help="Process at most one pending command"
    )

    args = parser.parse_args()

    print("Configuration Service starting...", flush=True)
    print(f"Worker endpoint: {WORKER_ADDRESS}", flush=True)

    with connect_database() as connection:

        # Prevent two publishers from processing commands
        # for the same worker simultaneously.
        lock = connection.execute(
            """
            SELECT pg_try_advisory_lock(
                hashtextextended(%s, 0)
            ) AS acquired
            """,
            (f"configuration:{WORKER_ID}",)
        ).fetchone()

        if not lock["acquired"]:
            raise RuntimeError(
                "Another configuration publisher is running"
            )

        register_worker(connection)

        with grpc.insecure_channel(WORKER_ADDRESS) as channel:

            stub = (
                worker_control_pb2_grpc.WorkerControlStub(channel)
            )

            while True:

                prepared = prepare_command(connection)

                if prepared is not None:

                    command, config, lease = prepared

                    try:
                        send_configuration(
                            stub,
                            command,
                            config,
                            lease
                        )

                        mark_delivered(connection, command)

                    except (grpc.RpcError, RuntimeError) as error:

                        mark_retry(connection, command, error)

                if args.once:
                    break

                time.sleep(POLL_INTERVAL)


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nConfiguration Service stopped.")
