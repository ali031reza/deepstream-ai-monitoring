# Tables, relations, and the Kafka message

The pipeline reads `cameras`, `camera_config_revisions`, and `camera_config_revision_models`. A qualifying frame is written to `camera_events`. `camera_current_config` is the view of the revision selected by `current_config_version`.

## How the rows connect

```mermaid
flowchart TB
  cameras["cameras<br/>PK camera_id<br/>FK current_config_version"]
  revisions["camera_config_revisions<br/>PK camera_id + config_version"]
  models["camera_config_revision_models<br/>PK camera_id + config_version + model_id"]
  events["camera_events<br/>PK event_id<br/>FK camera_id<br/>FK camera_id + config_version"]

  cameras -->|"current_config_version picks one revision"| revisions
  cameras -->|"camera_id owns every revision of that camera"| revisions
  revisions -->|"one revision has its model rows"| models
  cameras -->|"every event names its camera"| events
  revisions -->|"config_version names the revision used for that frame"| events
```

For camera-01 the current pointer is revision 1. That revision is zone A and storage root `s3://camera-events/events/camera-01`. Its model rows are `fire` with `is_active` false and `person` with `is_active` true. An event may leave `config_version` empty when the revision for that frame was not known. When it is set, it must be a revision of the same camera.

## cameras

| Column | Type | |
| --- | --- | --- |
| camera_id | text | primary key |
| name | text | |
| rtsp_url | text | |
| credential_ref | text | reference, not the secret |
| enabled | boolean | |
| created_at | timestamp with time zone | |
| current_config_version | integer | points at one revision of this camera |

## camera_config_revisions

| Column | Type | |
| --- | --- | --- |
| camera_id | text | primary key, and foreign key to cameras |
| config_version | integer | primary key |
| zone | text | |
| region | text | |
| event_storage_root | text | |
| applied_at | timestamp with time zone | |

A revision row is not updated or deleted. A change of zone, region, storage root, or model assignment inserts the next version and moves `current_config_version`.

## camera_config_revision_models

| Column | Type | |
| --- | --- | --- |
| camera_id | text | primary key, and foreign key to the revision |
| config_version | integer | primary key, and foreign key to the revision |
| model_id | text | primary key |
| is_active | boolean | true means this model is enabled on that revision |

One row means the model is available on that revision. `is_active` means it is turned on.

## camera_events

| Column | Type | |
| --- | --- | --- |
| event_id | text | primary key |
| camera_id | text | foreign key to cameras |
| config_version | integer | foreign key to the revision, with camera_id; empty when unknown |
| source_session_id | text | |
| frame_sequence | bigint | |
| model_id | text | |
| event_type | text | |
| event_at | timestamp with time zone | |
| source_video_ms | double precision | |
| detections | jsonb | |
| event_bucket | text | |
| clean_key | text | |
| clean_bytes | bigint | |
| clean_sha256 | character(64) | |
| boxed_key | text | |
| boxed_bytes | bigint | |
| boxed_sha256 | character(64) | |
| payload_sha256 | character(64) | |
| primary_class | text | |
| primary_confidence | double precision | |
| primary_detection_index | integer | zero-based index into detections |
| engine_digest | text | SHA-256 of the TensorRT engine file |

`event_id` is `uuid5` of camera, session, frame, and model. The same session, model, and frame is one row. An exact retry keeps that row.

## Kafka message

Topic: `yolo11n-person-results`.

The bytes on the wire are Protobuf `ai_monitoring.InferenceResult`, schema version `2.0`. This is the first sampled frame from the verified 500-frame session `ed596380a960447db69a4b9756fa05df`. It is not an event: the clip had no person at or above 0.65, so PostgreSQL stored no row and MinIO stored no JPEG. `worker_id` is `hostname:pid` at runtime and is not part of the event id. Stage timings are on the message and are not copied into the result manifest, so they are not repeated here.

```json
{
  "camera_id": "camera-01",
  "frame_id": "ed596380a960447db69a4b9756fa05df:000000000000",
  "model_id": "yolo11n-person",
  "processed_at_ms": 1795253097293,
  "status": "processed",
  "is_event": false,
  "captured_at_ms": 1795253097047,
  "source_session_id": "ed596380a960447db69a4b9756fa05df",
  "result_id": "c776c0de-f9d8-5d66-b337-9d03a7727472",
  "frame_sequence": 0,
  "gpu_id": 0,
  "frame_width": 1920,
  "frame_height": 1080,
  "model_input_size": 640,
  "detections": [],
  "schema_version": "2.0",
  "camera_config_version": 1,
  "engine_digest": "87dbd7f0af31fc5f365bc929e9654f749e1201e621dfb7a37517c30d54b2a4e4"
}
```

A qualifying frame sets `is_event` and adds `event_type`, `storage_key`, `image_format`, `image_size_bytes`, `image_sha256`, `event_storage_root`, `boxed_key`, `boxed_bytes`, `boxed_sha256`, `source_video_ms`, `primary_class`, `primary_confidence`, and `primary_detection_index`. The clean JPEG key is one object per source frame. The boxed key includes the model id. `result_id` stays `uuid5(camera_id, source_session_id, frame_sequence, model_id)`. An exact retry of the same payload does not create a second `camera_events` row.
