-- M4 demo slice: learning sessions as an event log (07 §8). The learner state is rebuilt by
-- replaying `response_graded` events; each such event also stores the state it produced.
CREATE TABLE learning_session (
    id         uuid PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE learning_event (
    session_id uuid NOT NULL REFERENCES learning_session (id) ON DELETE CASCADE,
    seq        integer NOT NULL CHECK (seq > 0),
    kind       text NOT NULL CHECK (kind IN ('activity_presented', 'response_graded')),
    payload    jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (session_id, seq)
);
