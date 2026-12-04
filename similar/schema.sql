-- Applied on startup by the consumer and the API. Idempotent.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS companies (
    registration_number text PRIMARY KEY,                       -- normalised SYN-NNNNNN
    -- Profile: replaced as a whole by a newer upsert (DESIGN.md §3.1).
    company_name        text,                                   -- null only when a strike-off arrived before any upsert
    nature_of_business  text,
    industry            text,
    state               text,
    profile_updated_at  timestamptz NOT NULL DEFAULT '-infinity',-- source time of the profile; -infinity = undated
    text_hash           text,
    embedding_source    text CHECK (embedding_source IN ('description', 'fallback')),
    embedding           vector(384),
    -- Strike-off: its own column, so the outcome doesn't depend on arrival order.
    struck_off_at       timestamptz,
    -- Shown on the portal and in other companies' panels.
    is_listed           boolean GENERATED ALWAYS AS (
                            company_name IS NOT NULL
                            AND (struck_off_at IS NULL OR profile_updated_at > struck_off_at)
                        ) STORED
);

-- One embedding per distinct text and model: about 200 texts cover the feed's 2,000 companies.
CREATE TABLE IF NOT EXISTS embeddings (
    model     text NOT NULL,
    text_hash text NOT NULL,
    embedding vector(384) NOT NULL,
    PRIMARY KEY (model, text_hash)
);

-- Messages we could not use. Kept with the raw body so they can be inspected and replayed.
CREATE TABLE IF NOT EXISTS rejected_events (
    id          bigserial PRIMARY KEY,
    message_id  text,
    reason      text NOT NULL,
    detail      text,
    body        bytea NOT NULL,
    received_at timestamptz NOT NULL DEFAULT now()
);
