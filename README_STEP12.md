# Step 12 implementation: event frames, MinIO, outbox, Kafka

This patch extends the existing one-camera / one-model project. It does not
replace the YOLO11n custom processor or change the current detection rule.

## What it adds

1. `event_capture_worker.cpp` is a small GStreamer/DeepStream application.
   It runs the current RTSP -> `nvstreammux` -> `nvinferserver` pipeline,
   demuxes the one camera, converts the unannotated frame to RGB, and reads
   the existing `NvDsFrameMeta` object detections.
2. The existing `EventRules` are preserved: COCO person (`class_id=0`),
   confidence >= 0.60, two-second cooldown.
3. Event RGB data and its JSON envelope are written by a dedicated C++
   spool thread into an atomic `ready/<event_id>/` directory. The streaming
   callback waits for the local spool commit, not for MinIO or PostgreSQL.
   The spool is bounded in memory and stops the pipeline with an explicit
   error if its configured disk budget is exceeded.
4. `event_upload_worker.py` encodes only those retained RGB frames as JPEG,
   caches the JPEG in the durable spool, uploads it to MinIO, verifies the
   object, and then inserts the completed envelope into the existing
   `event_publish_outbox` table.
5. `event_outbox_publisher.py` publishes pending outbox rows asynchronously
   to Kafka, keyed by `camera_id`, and marks them delivered only after Kafka
   acknowledgement. Failed sends are retried with the same `event_id`.
6. MinIO retention targets 5,000,000,000 bytes (5 GB decimal). It deletes
   oldest eligible JPEGs only. An image is eligible only after its outbox
   row is Kafka-acknowledged. Pending images are protected.
7. SQL rows are never deleted or updated by the MinIO retention process.

## Object layout and event envelope

Bucket: `ai-monitoring`

Object key:

```text
camera_01/YYYY/MM/DD/<event_id>.jpg
```

The Kafka event contains metadata and this image reference, never JPEG bytes:

```json
{
  "image": {
    "bucket": "ai-monitoring",
    "object_key": "camera_01/2026/12/03/evt_<id>.jpg",
    "content_type": "image/jpeg",
    "sha256": "<sha256>",
    "size_bytes": 123456
  }
}
```

The rest of the event envelope retains the production document fields:
`schema_version`, `event_id`, `camera_id`, `worker_id`,
`source_session_id`, `assignment_epoch`, `config_version`, `frame_number`,
`source_timestamp`, `event_timestamp`, `model_id`, `model_version`,
`event_type`, and `model_output`.

`source_timestamp` is the wall-clock time at the inference callback because
the current webcam/RTSP path does not provide a synchronized absolute camera
capture timestamp. `buffer_pts_ns` is retained separately as the source
stream's presentation timestamp.

## Important deployment choice

The existing DeepStream worker container already has a bind mount:

```text
host project root -> /workspace
```

The spool uses `/workspace/var/event-spool`, which is therefore persistent
on the VM and visible to the uploader container. **Do not recreate the
DeepStream worker container just to add a volume.** The current container
contains the installed custom YOLO11n library and the copied inference config
under `/tmp`; recreating it could remove those container-layer changes.

The new uploader and publisher containers use the existing
`ai-monitoring/deepstream-worker:dev` image. No NVIDIA image rebuild is
required for these Python services.

## Apply the patch

From the repository root, extract the patch archive over the project:

```bash
tar -xzf /tmp/step12-implementation.tar.gz -C .
```

If you downloaded the patch under a different path, substitute that path.

Review the changes:

```bash
git status --short
git diff -- src/storage/event_frame_store.py src/worker/control_agent.py deploy/docker/compose.yaml
```

Validate Compose without restarting anything:

```bash
sudo docker compose \
  --env-file .env.docker \
  -f deploy/docker/compose.yaml \
  config --quiet
```

## Build the capture executable in the existing worker container

Keep the current worker container running. The source tree is already mounted
at `/workspace`.

```bash
sudo docker exec ai-monitoring-deepstream-worker-0 \
  make -C /workspace/deploy/docker/deepstream event_capture_worker
```

Expected executable:

```text
/workspace/deploy/docker/deepstream/build/event_capture_worker
```

Check its dynamic dependencies:

```bash
sudo docker exec ai-monitoring-deepstream-worker-0 bash -lc '
ldd /workspace/deploy/docker/deepstream/build/event_capture_worker
'
```

No `not found` entries should appear.

## Ensure the Kafka topic exists

The publisher writes to `model_1.results`. Create it only if it does not
already exist:

```bash
sudo docker exec ai-monitoring-kafka \
  /opt/kafka/bin/kafka-topics.sh \
  --bootstrap-server kafka:9092 \
  --create --if-not-exists \
  --topic model_1.results \
  --partitions 3 \
  --replication-factor 1
```

## Start the two new services

This starts only the uploader and publisher (and any unhealthy dependencies).
It does not recreate the existing DeepStream worker:

```bash
sudo docker compose \
  --env-file .env.docker \
  -f deploy/docker/compose.yaml \
  up -d event-uploader event-outbox-publisher
```

Inspect their logs:

```bash
sudo docker logs --tail 100 ai-monitoring-event-uploader
sudo docker logs --tail 100 ai-monitoring-event-outbox-publisher
```

## Switch the camera to the event-capture application

The current `control_agent.py` process is already running the old
`gst-launch-1.0` pipeline. It must be restarted once so it can launch the
new event-capture application. **Do not recreate the Docker worker
container.**

1. Keep MinIO, PostgreSQL, Kafka, Triton, and the two new services running.
2. If the old host-side `python -m src.worker.control_agent` process is
   running, press Ctrl+C in that terminal. Its existing lease wrapper stops
   the old DeepStream pipeline.
3. Requeue the latest delivered camera command so the restarted agent receives
   the same camera configuration. Run this only after stopping the old agent:

```bash
sudo docker exec -i ai-monitoring-postgres psql \
  -U ai_app -d ai_monitoring <<'SQL'
BEGIN;

UPDATE camera_assignments
SET status = 'pending',
    lease_expires_at = NOW() + INTERVAL '5 minutes',
    updated_at = NOW()
WHERE camera_id = 'camera_01'
  AND worker_id = 'server-1-gpu-0'
  AND status = 'active';

UPDATE config_command_outbox
SET status = 'pending',
    attempts = 0,
    last_error = NULL,
    next_retry_at = NOW(),
    delivered_at = NULL
WHERE command_id = (
    SELECT command_id
    FROM config_command_outbox
    WHERE camera_id = 'camera_01'
      AND worker_id = 'server-1-gpu-0'
    ORDER BY created_at DESC
    LIMIT 1
);

COMMIT;
SQL
```

4. In the host project virtual environment, start the updated worker agent.
   Ensure the RTSP environment variable named by the camera's
   `rtsp_secret_ref` is exported in this terminal:

```bash
cd ~/projects/deepstream-ai-monitoring-gpu
source .venv-proto/bin/activate
python -m src.worker.control_agent
```

5. In another host terminal, redeliver the pending camera configuration:

```bash
cd ~/projects/deepstream-ai-monitoring-gpu
source .venv-proto/bin/activate

export GPU_UUID="$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -n 1)"

POSTGRES_PASSWORD="$(sudo docker exec ai-monitoring-postgres printenv POSTGRES_PASSWORD)" \
python -m src.configuration.service --once
```

Expected result: `Configuration delivered: camera_01`.

The updated agent builds the capture executable incrementally if needed and
starts it under the existing assignment lease. The inference config remains
at `/tmp/config_infer_yolo11n.txt` in the existing worker container, matching
the current deployment. `MODEL_1_VERSION` defaults to `"1"` in the host-side
agent; export a different value before starting it if the deployed Triton
model repository version is different.

## End-to-end verification

1. Confirm a qualifying person detection produces `[EVENT_CAPTURED]` and
   `[EVENT_SPOOLED]` in the worker-agent output.
2. Confirm the uploader logs `Event committed`.
3. Confirm an outbox row exists:

```sql
SELECT
    event_id,
    topic,
    camera_id,
    status,
    payload->'image' AS image
FROM event_publish_outbox
ORDER BY created_at DESC
LIMIT 10;
```

4. Confirm the publisher logs `Kafka acknowledged event_id=...`.
5. Confirm the Kafka topic receives JSON metadata (no image bytes).
6. Confirm the MinIO objects through the S3 API from the uploader container:

```bash
sudo docker exec -i ai-monitoring-event-uploader python3 - <<'PY'
import os
import boto3
from botocore.config import Config

client = boto3.client(
    "s3",
    endpoint_url=os.environ["OBJECT_STORE_ENDPOINT"],
    aws_access_key_id=os.environ["OBJECT_STORE_ACCESS_KEY"],
    aws_secret_access_key=os.environ["OBJECT_STORE_PASSWORD"],
    region_name="us-east-1",
    config=Config(s3={"addressing_style": "path"}),
)

for page in client.get_paginator("list_objects_v2").paginate(
    Bucket=os.environ["OBJECT_STORE_BUCKET"],
    Prefix="camera_01/",
):
    for item in page.get("Contents", []):
        print(item["Key"], item["Size"])
PY
```

## Retention behavior

- Threshold: 5,000,000,000 bytes.
- Sweep interval: 30 seconds by default.
- Deletion order: oldest `LastModified` first.
- Only objects referenced by `event_publish_outbox.status='delivered'`
  are eligible.
- Pending/in-flight events are protected so Kafka cannot receive a reference
  to an image that was deleted before acknowledgement.
- The retention worker issues MinIO object deletes only. It never issues
  `DELETE`, `TRUNCATE`, or `UPDATE` against SQL event rows.
- If protected objects alone exceed 5 GB, MinIO can temporarily remain above
  the threshold. The worker logs a warning rather than deleting an image
  needed by an event that has not been acknowledged.

## Recovery behavior

- DeepStream commits each event to an atomic local spool directory.
- The uploader keeps the directory until both MinIO upload and SQL outbox
  insertion have succeeded.
- JPEG bytes are cached in the spool before upload, so a process restart
  reuses identical bytes and the same deterministic object key.
- MinIO upload retries are idempotent and verify the existing object on
  duplicate event IDs.
- The publisher uses a PostgreSQL lease for claimed rows. A process crash
  leaves the row recoverable after the lease expires.
- A Kafka acknowledgement followed by a database update failure can cause a
  duplicate Kafka record on retry. Downstream consumers must deduplicate on
  `event_id`, as required by the architecture.

## Scope boundary

This patch creates durable `event_publish_outbox` records and publishes them
to Kafka. The uploaded source bundle contains reusable consumer and async
batch-writer classes, but no runnable service that materializes Kafka records
into the separate `events` table. That downstream Kafka-to-`events` database
consumer remains a separate integration task; this patch does not claim that
the `events` table is populated by the outbox publisher itself.
