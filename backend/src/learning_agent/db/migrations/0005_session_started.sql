-- M5: a session records its starting skill in a `session_started` event (07 §7.4).
ALTER TABLE learning_event DROP CONSTRAINT learning_event_kind_check;
ALTER TABLE learning_event ADD CONSTRAINT learning_event_kind_check
    CHECK (kind IN ('session_started', 'activity_presented', 'response_graded'));
