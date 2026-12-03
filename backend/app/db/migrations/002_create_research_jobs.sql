CREATE TABLE IF NOT EXISTS research_jobs (

    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    user_id UUID NOT NULL
        REFERENCES users(id)
        ON DELETE CASCADE,

    query TEXT NOT NULL,

    status VARCHAR(50) NOT NULL DEFAULT 'pending',

    depth INTEGER NOT NULL DEFAULT 2,

    max_sources INTEGER NOT NULL DEFAULT 10,

    iteration INTEGER NOT NULL DEFAULT 0,

    research_plan JSONB,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT valid_research_depth
        CHECK (depth BETWEEN 1 AND 5),

    CONSTRAINT valid_max_sources
        CHECK (max_sources > 0),

    CONSTRAINT valid_iteration
        CHECK (iteration >= 0)
);

CREATE INDEX IF NOT EXISTS idx_research_jobs_user_id
ON research_jobs(user_id);

CREATE INDEX IF NOT EXISTS idx_research_jobs_status
ON research_jobs(status);

CREATE INDEX IF NOT EXISTS idx_research_jobs_created_at
ON research_jobs(created_at DESC);
