CREATE TABLE IF NOT EXISTS research_quality_evaluations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    research_job_id UUID NOT NULL
        REFERENCES research_jobs(id) ON DELETE CASCADE,

    iteration INTEGER NOT NULL DEFAULT 0,

    overall_score SMALLINT NOT NULL,
    source_coverage_score SMALLINT NOT NULL,
    evidence_sufficiency_score SMALLINT NOT NULL,
    question_coverage_score SMALLINT NOT NULL,

    unresolved_contradictions INTEGER NOT NULL DEFAULT 0,

    decision VARCHAR(40) NOT NULL,
    summary TEXT NOT NULL,

    unanswered_questions JSONB NOT NULL DEFAULT '[]'::jsonb,
    research_gaps JSONB NOT NULL DEFAULT '[]'::jsonb,
    recommended_queries JSONB NOT NULL DEFAULT '[]'::jsonb,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT valid_overall_score
        CHECK (overall_score BETWEEN 0 AND 100),

    CONSTRAINT valid_source_coverage_score
        CHECK (source_coverage_score BETWEEN 0 AND 100),

    CONSTRAINT valid_evidence_sufficiency_score
        CHECK (evidence_sufficiency_score BETWEEN 0 AND 100),

    CONSTRAINT valid_question_coverage_score
        CHECK (question_coverage_score BETWEEN 0 AND 100),

    CONSTRAINT valid_unresolved_contradictions
        CHECK (unresolved_contradictions >= 0),

    CONSTRAINT valid_quality_decision
        CHECK (decision IN ('ready_for_report', 'needs_more_research')),

    CONSTRAINT unique_quality_evaluation_per_iteration
        UNIQUE (research_job_id, iteration)
);

CREATE INDEX IF NOT EXISTS idx_quality_evaluations_job_id
ON research_quality_evaluations(research_job_id);

CREATE INDEX IF NOT EXISTS idx_quality_evaluations_decision
ON research_quality_evaluations(decision);