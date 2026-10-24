-- 0003 (M6a R7): one row per LLM call, failed or not (07 §7, §12.2), for cost and debugging.
-- Stand-alone table: ref_type / ref_id link a call to a record without a foreign key.
-- Neither the prompt nor the answer is stored; input_hash names the replay fixture.

CREATE TABLE llm_call_log (
    id             bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ts             timestamptz NOT NULL,
    call_site      text NOT NULL,                  -- "chat.answer"
    prompt_version text NOT NULL,                  -- "v1"
    model          text NOT NULL,                  -- as reported by the provider
    input_hash     text NOT NULL CHECK (input_hash ~ '^[0-9a-f]{64}$'),
    mode           text NOT NULL CHECK (mode IN ('live', 'record', 'replay')),
    tokens_in      integer CHECK (tokens_in >= 0),  -- NULL when the provider did not say
    tokens_out     integer CHECK (tokens_out >= 0),
    latency_ms     integer NOT NULL CHECK (latency_ms >= 0),
    cost_est       numeric,                        -- NULL until a price table exists (free tier)
    ok             boolean NOT NULL,
    error          text,                           -- "<error class>: <message>" when not ok
    ref_type       text,
    ref_id         text,
    CHECK (ok = (error IS NULL))
);

CREATE INDEX llm_call_log_site_ts_idx ON llm_call_log (call_site, ts);
