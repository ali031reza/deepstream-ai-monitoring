BEGIN;

SET search_path TO public;

-- =========================================================
-- 1. CAMERAS
-- =========================================================

CREATE TABLE cameras (
    camera_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    zone_id TEXT,
    camera_enabled BOOLEAN NOT NULL DEFAULT TRUE,
    current_config_version BIGINT NOT NULL DEFAULT 1,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CHECK (current_config_version > 0)
);


-- =========================================================
-- 2. CAMERA CONFIGURATION VERSIONS
-- =========================================================

CREATE TABLE camera_config_versions (
    camera_id TEXT NOT NULL REFERENCES cameras(camera_id),
    version BIGINT NOT NULL,
    config JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    PRIMARY KEY (camera_id, version),

    CHECK (version > 0)
);

ALTER TABLE cameras
ADD CONSTRAINT fk_camera_current_config
FOREIGN KEY (camera_id, current_config_version)
REFERENCES camera_config_versions(camera_id, version)
DEFERRABLE INITIALLY DEFERRED;


-- =========================================================
-- 3. WORKER HEARTBEATS
-- =========================================================

CREATE TABLE worker_heartbeats (
    worker_id TEXT PRIMARY KEY,
    gpu_uuid TEXT NOT NULL,
    health TEXT NOT NULL DEFAULT 'unknown',
    last_seen TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    applied_state JSONB NOT NULL DEFAULT '{}'::JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);


-- =========================================================
-- 4. CAMERA ASSIGNMENTS
-- =========================================================

CREATE TABLE camera_assignments (
    camera_id TEXT PRIMARY KEY
        REFERENCES cameras(camera_id),

    worker_id TEXT NOT NULL
        REFERENCES worker_heartbeats(worker_id),

    assignment_epoch BIGINT NOT NULL DEFAULT 1,
    lease_expires_at TIMESTAMPTZ NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CHECK (assignment_epoch > 0)
);

CREATE INDEX idx_camera_assignments_worker
ON camera_assignments(worker_id);


-- =========================================================
-- 5. CAMERA ASSIGNMENT HISTORY
-- =========================================================

CREATE TABLE camera_assignment_history (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    camera_id TEXT NOT NULL REFERENCES cameras(camera_id),
    worker_id TEXT NOT NULL,
    assignment_epoch BIGINT NOT NULL,
    status TEXT NOT NULL,
    reason TEXT,
    changed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CHECK (assignment_epoch > 0)
);

CREATE INDEX idx_assignment_history_camera
ON camera_assignment_history(camera_id, changed_at DESC);


-- =========================================================
-- 6. MODEL RUNTIME STATE
-- =========================================================

CREATE TABLE model_runtime_state (
    worker_id TEXT NOT NULL
        REFERENCES worker_heartbeats(worker_id),

    model_id TEXT NOT NULL,
    model_version TEXT NOT NULL,

    desired_instances INTEGER NOT NULL DEFAULT 1,
    observed_instances INTEGER NOT NULL DEFAULT 0,

    status TEXT NOT NULL DEFAULT 'pending',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    PRIMARY KEY (worker_id, model_id),

    CHECK (desired_instances >= 0),
    CHECK (observed_instances >= 0)
);


-- =========================================================
-- 7. CONTROLLER ACTIONS
-- =========================================================

CREATE TABLE controller_actions (
    action_id TEXT PRIMARY KEY,
    action_type TEXT NOT NULL,

    worker_id TEXT,
    camera_id TEXT,
    model_id TEXT,

    status TEXT NOT NULL DEFAULT 'pending',
    details JSONB NOT NULL DEFAULT '{}'::JSONB,

    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ,

    CHECK (attempts >= 0)
);

CREATE INDEX idx_controller_actions_status
ON controller_actions(status, created_at);


-- =========================================================
-- 8. CONFIGURATION COMMAND OUTBOX
-- =========================================================

CREATE TABLE config_command_outbox (
    command_id TEXT PRIMARY KEY,

    worker_id TEXT NOT NULL,

    camera_id TEXT NOT NULL,
    config_version BIGINT NOT NULL,
    assignment_epoch BIGINT NOT NULL,

    payload JSONB NOT NULL,

    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    next_retry_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    delivered_at TIMESTAMPTZ,

    FOREIGN KEY (camera_id, config_version)
        REFERENCES camera_config_versions(camera_id, version),

    CHECK (attempts >= 0),
    CHECK (assignment_epoch > 0)
);

CREATE INDEX idx_config_outbox_pending
ON config_command_outbox(next_retry_at, created_at)
WHERE status = 'pending';


-- =========================================================
-- 9. EVENT PUBLISH OUTBOX
-- =========================================================

CREATE TABLE event_publish_outbox (
    event_id TEXT PRIMARY KEY,

    topic TEXT NOT NULL,
    camera_id TEXT NOT NULL,

    payload JSONB NOT NULL,

    status TEXT NOT NULL DEFAULT 'pending',

    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    next_retry_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    delivered_at TIMESTAMPTZ,

    CHECK (attempts >= 0),

    CHECK (
        status IN ('pending', 'publishing', 'delivered', 'failed')
    )
);

CREATE INDEX idx_event_outbox_pending
ON event_publish_outbox(next_retry_at, created_at)
WHERE status = 'pending';


-- =========================================================
-- 10. EVENTS
-- =========================================================

CREATE TABLE events (
    event_id TEXT PRIMARY KEY,

    camera_id TEXT NOT NULL,
    model_id TEXT NOT NULL,

    event_timestamp TIMESTAMPTZ NOT NULL,

    object_bucket TEXT NOT NULL,
    object_key TEXT NOT NULL,

    payload JSONB NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_events_camera_timestamp
ON events(camera_id, event_timestamp DESC);

CREATE INDEX idx_events_model_timestamp
ON events(model_id, event_timestamp DESC);

CREATE INDEX idx_events_timestamp
ON events(event_timestamp DESC);

CREATE INDEX idx_events_object_reference
ON events(object_bucket, object_key);


COMMIT;
