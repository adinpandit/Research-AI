CREATE TABLE IF NOT EXISTS research_claims (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    research_job_id UUID NOT NULL
        REFERENCES research_jobs(id)
        ON DELETE CASCADE,

    source_id UUID NOT NULL
        REFERENCES research_sources(id)
        ON DELETE CASCADE,

    claim TEXT NOT NULL,

    category VARCHAR(30) NOT NULL,

    confidence DOUBLE PRECISION NOT NULL,

    importance SMALLINT NOT NULL DEFAULT 3,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT valid_claim_category
        CHECK (
            category IN (
                'fact',
                'statistic',
                'opinion',
                'prediction',
                'definition'
            )
        ),

    CONSTRAINT valid_claim_confidence
        CHECK (confidence BETWEEN 0 AND 1),

    CONSTRAINT valid_claim_importance
        CHECK (importance BETWEEN 1 AND 5),

    CONSTRAINT unique_claim_per_source
        UNIQUE (source_id, claim)
);


CREATE TABLE IF NOT EXISTS research_evidence (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    claim_id UUID NOT NULL
        REFERENCES research_claims(id)
        ON DELETE CASCADE,

    quote TEXT NOT NULL,

    evidence_type VARCHAR(30) NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT valid_evidence_type
        CHECK (
            evidence_type IN (
                'direct_quote',
                'statistic',
                'paraphrase'
            )
        ),

    CONSTRAINT unique_evidence_per_claim
        UNIQUE (claim_id, quote)
);


CREATE INDEX IF NOT EXISTS idx_research_claims_job_id
    ON research_claims(research_job_id);

CREATE INDEX IF NOT EXISTS idx_research_claims_source_id
    ON research_claims(source_id);

CREATE INDEX IF NOT EXISTS idx_research_claims_category
    ON research_claims(category);

CREATE INDEX IF NOT EXISTS idx_research_evidence_claim_id
    ON research_evidence(claim_id);