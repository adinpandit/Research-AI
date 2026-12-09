CREATE TABLE IF NOT EXISTS research_claim_groups (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    research_job_id UUID NOT NULL
        REFERENCES research_jobs(id)
        ON DELETE CASCADE,

    canonical_claim TEXT NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE (id, research_job_id)
);


CREATE TABLE IF NOT EXISTS research_claim_group_members (
    group_id UUID NOT NULL
        REFERENCES research_claim_groups(id)
        ON DELETE CASCADE,

    claim_id UUID NOT NULL
        REFERENCES research_claims(id)
        ON DELETE CASCADE,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    PRIMARY KEY (group_id, claim_id),

    -- Each extracted claim belongs to one group.
    UNIQUE (claim_id)
);


CREATE TABLE IF NOT EXISTS research_fact_checks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    research_job_id UUID NOT NULL
        REFERENCES research_jobs(id)
        ON DELETE CASCADE,

    group_id UUID NOT NULL,

    verdict VARCHAR(30) NOT NULL,

    explanation TEXT NOT NULL,

    confidence DOUBLE PRECISION NOT NULL,

    supporting_source_ids UUID[] NOT NULL DEFAULT '{}',

    contradicting_source_ids UUID[] NOT NULL DEFAULT '{}',

    missing_information TEXT[] NOT NULL DEFAULT '{}',

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT valid_fact_check_verdict
        CHECK (
            verdict IN (
                'supported',
                'contradicted',
                'insufficient_evidence'
            )
        ),

    CONSTRAINT valid_fact_check_confidence
        CHECK (confidence BETWEEN 0 AND 1),

    CONSTRAINT unique_fact_check_per_group
        UNIQUE (group_id),

    CONSTRAINT fact_check_group_job_fk
        FOREIGN KEY (group_id, research_job_id)
        REFERENCES research_claim_groups(id, research_job_id)
        ON DELETE CASCADE
);


CREATE INDEX IF NOT EXISTS idx_claim_groups_job_id
    ON research_claim_groups(research_job_id);

CREATE INDEX IF NOT EXISTS idx_claim_group_members_claim_id
    ON research_claim_group_members(claim_id);

CREATE INDEX IF NOT EXISTS idx_fact_checks_job_id
    ON research_fact_checks(research_job_id);

CREATE INDEX IF NOT EXISTS idx_fact_checks_verdict
    ON research_fact_checks(verdict);

CREATE INDEX IF NOT EXISTS idx_fact_checks_group_id
    ON research_fact_checks(group_id);