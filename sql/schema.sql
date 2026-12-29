CREATE TABLE IF NOT EXISTS ledger (
    id BIGSERIAL PRIMARY KEY,
    order_id TEXT NOT NULL,
    idempotency_key TEXT,
    amount_minor BIGINT NOT NULL,
    status TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_ledger_idempotency_key
    ON ledger (idempotency_key)
    WHERE idempotency_key IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_ledger_order_id
    ON ledger (order_id);

CREATE TABLE IF NOT EXISTS actions (
    id BIGSERIAL PRIMARY KEY,
    business_key TEXT NOT NULL UNIQUE,
    run_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    amount_minor BIGINT NOT NULL,
    state TEXT NOT NULL CHECK (
        state IN (
            'INTENT_RECORDED',
            'IN_FLIGHT',
            'VERIFYING',
            'CONFIRMED',
            'NOT_FOUND',
            'HUMAN_REVIEW'
        )
    ),
    retry_count INTEGER NOT NULL DEFAULT 0,
    lease_until TIMESTAMPTZ,
    http_note TEXT,
    customer_msg TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS email_log (
    id BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    business_key TEXT NOT NULL,
    body TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_email_log_faultline_business_key
    ON email_log (business_key)
    WHERE mode = 'faultline';
