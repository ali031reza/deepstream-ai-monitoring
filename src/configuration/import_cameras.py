import os
import json
import uuid
from pathlib import Path

import yaml
import psycopg

from psycopg.types.json import Jsonb
from google.protobuf.json_format import ParseDict

from src.proto.camera_config_pb2 import CameraConfig


CONFIG_PATH = Path("configs/cameras/cameras.yaml")


# =========================================================
# Load and validate camera configuration
# =========================================================

def load_cameras():

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        document = yaml.safe_load(file)

    if document["schema_version"] != 1:
        raise ValueError("Unsupported YAML schema version")

    cameras = document["cameras"]

    if not isinstance(cameras, list) or not cameras:
        raise ValueError("No cameras defined")

    return cameras


# =========================================================
# Convert YAML to Protobuf-compatible configuration
# =========================================================

def build_config(camera):

    inference = camera["inference"]

    config = {
        "camera_id": camera["camera_id"],
        "name": camera["name"],
        "zone_id": camera["zone_id"],
        "camera_enabled": camera["camera_enabled"],
        "rtsp_secret_ref": camera["rtsp_secret_ref"],

        "source": camera["source"],

        "inference": {
            "target_fps": inference["target_fps"],
            "mode": inference["mode"]
        },

        "available_model_ids": inference["available_models"],
        "enabled_model_ids": inference["enabled_models"],

        "assignment": camera["assignment"],
        "config_version": camera["config_version"]
    }

    # Validate the structure against our Protobuf contract
    message = ParseDict(config, CameraConfig())

    if not message.camera_id:
        raise ValueError("Missing camera_id")

    if not message.assignment.worker_id:
        raise ValueError("Missing worker_id")

    if message.config_version < 1:
        raise ValueError("Invalid configuration version")

    if message.assignment.assignment_epoch < 1:
        raise ValueError("Invalid assignment epoch")

    if message.source.width < 1 or message.source.height < 1:
        raise ValueError("Invalid camera resolution")

    if not 0 < message.inference.target_fps <= message.source.source_fps:
        raise ValueError("Invalid inference FPS")

    if not set(message.enabled_model_ids).issubset(
        message.available_model_ids
    ):
        raise ValueError("Enabled models must be available")

    if not message.rtsp_secret_ref.startswith("env:"):
        raise ValueError("Expected an RTSP environment reference")

    return config


# =========================================================
# Import camera configuration into PostgreSQL
# =========================================================

def import_camera(cursor, config):

    camera_id = config["camera_id"]
    version = config["config_version"]

    worker_id = config["assignment"]["worker_id"]
    epoch = config["assignment"]["assignment_epoch"]

    # Stable command ID for idempotent imports
    command_id = "cmd_" + uuid.uuid5(
        uuid.NAMESPACE_URL,
        json.dumps([camera_id, version, worker_id, epoch])
    ).hex

    # -----------------------------------------------------
    # 1. Register camera
    # -----------------------------------------------------

    cursor.execute(
        """
        INSERT INTO cameras (
            camera_id,
            name,
            zone_id,
            camera_enabled,
            current_config_version
        )
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (camera_id) DO NOTHING
        RETURNING camera_id
        """,
        (
            camera_id,
            config["name"],
            config["zone_id"],
            config["camera_enabled"],
            version
        )
    )

    inserted = cursor.fetchone()

    if inserted is None:

        cursor.execute(
            """
            SELECT c.current_config_version, v.config
            FROM cameras c
            JOIN camera_config_versions v
              ON v.camera_id = c.camera_id
             AND v.version = c.current_config_version
            WHERE c.camera_id = %s
            """,
            (camera_id,)
        )

        existing = cursor.fetchone()

        if existing == (version, config):
            return f"{camera_id}: already imported"

        raise ValueError(
            f"{camera_id}: existing configuration differs. "
            "Use the configuration update service."
        )

    # -----------------------------------------------------
    # 2. Store immutable configuration version
    # -----------------------------------------------------

    cursor.execute(
        """
        INSERT INTO camera_config_versions (
            camera_id,
            version,
            config
        )
        VALUES (%s, %s, %s)
        """,
        (
            camera_id,
            version,
            Jsonb(config)
        )
    )

    # -----------------------------------------------------
    # 3. Create pending configuration command
    # -----------------------------------------------------

    command_payload = {
        "command_id": command_id,
        "config": config
    }

    cursor.execute(
        """
        INSERT INTO config_command_outbox (
            command_id,
            worker_id,
            camera_id,
            config_version,
            assignment_epoch,
            payload,
            status
        )
        VALUES (%s, %s, %s, %s, %s, %s, 'pending')
        """,
        (
            command_id,
            worker_id,
            camera_id,
            version,
            epoch,
            Jsonb(command_payload)
        )
    )

    return f"{camera_id}: imported successfully"


# =========================================================
# Main
# =========================================================

def main():

    cameras = load_cameras()
    configs = [build_config(camera) for camera in cameras]

    camera_ids = [config["camera_id"] for config in configs]

    if len(camera_ids) != len(set(camera_ids)):
        raise ValueError("Duplicate camera IDs in YAML")

    results = []

    with psycopg.connect(
        host="127.0.0.1",
        port=5432,
        dbname="ai_monitoring",
        user="ai_app",
        password=os.environ["POSTGRES_PASSWORD"]
    ) as connection:

        with connection.cursor() as cursor:

            for config in configs:
                results.append(import_camera(cursor, config))

    for result in results:
        print(result)

    print("PostgreSQL transaction: COMMITTED")
    print("Camera configuration import: SUCCESS")


if __name__ == "__main__":
    main()
