CREATE TABLE IF NOT EXISTS research_sources (

    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    research_job_id UUID NOT NULL
        REFERENCES research_jobs(id)
        ON DELETE CASCADE,

    query TEXT NOT NULL,

    title TEXT NOT NULL,

    url TEXT NOT NULL,

    content TEXT NOT NULL DEFAULT '',

    score DOUBLE PRECISION,

    published_date TEXT,

    favicon TEXT,

    word_count INTEGER NOT NULL DEFAULT 0,

    character_count INTEGER NOT NULL DEFAULT 0,

    extraction_status VARCHAR(30) NOT NULL,

    extraction_error TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT valid_extraction_status
        CHECK (
            extraction_status IN ('success', 'failed', 'empty')
        ),

    CONSTRAINT valid_word_count
        CHECK (word_count >= 0),

    CONSTRAINT valid_character_count
        CHECK (character_count >= 0),

    CONSTRAINT unique_source_per_job
        UNIQUE (research_job_id, url)
);


CREATE INDEX IF NOT EXISTS idx_research_sources_job_id
ON research_sources(research_job_id);


CREATE INDEX IF NOT EXISTS idx_research_sources_status
ON research_sources(extraction_status);


CREATE INDEX IF NOT EXISTS idx_research_sources_score
ON research_sources(score DESC);