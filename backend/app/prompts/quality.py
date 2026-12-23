import json

QUALITY_EVALUATION_SYSTEM_PROMPT = """
You are the Research Quality Evaluator in an autonomous research system.
Evaluate whether research is sufficiently complete and reliable to answer
the original question. Assess source coverage, evidence sufficiency, question
coverage and unresolved material contradictions. Scores must be 0-100.
Use ready_for_report only when research is sufficiently complete and reliable.
Use needs_more_research when important questions remain unanswered, evidence
is insufficient, coverage is weak or material contradictions remain unresolved.
Recommend specific queries only when more research is needed. Do not invent
facts or treat unsupported claims as established. Return structured output.
"""

def _short(value, limit):
    return str(value or "")[:limit]

def build_quality_evaluation_prompt(query, research_brief, sources, claims, fact_checks):
    compact_sources = [{
        "title": _short(s.get("title"), 180),
        "url": _short(s.get("url"), 350),
        "extraction_status": s.get("extraction_status"),
        "score": s.get("score"),
        "word_count": s.get("word_count"),
    } for s in sources[:150]]

    ranked_claims = sorted(
        claims,
        key=lambda x: (x.get("importance") or 0, x.get("confidence") or 0),
        reverse=True,
    )[:150]

    compact_claims = []
    for c in ranked_claims:
        evidence = c.get("evidence") or []
        if isinstance(evidence, dict):
            evidence = [evidence]
        compact_claims.append({
            "id": str(c.get("id")),
            "claim": _short(c.get("claim"), 500),
            "category": c.get("category"),
            "confidence": c.get("confidence"),
            "importance": c.get("importance"),
            "source_id": str(c.get("source_id")),
            "source_title": _short(c.get("source_title"), 150),
            "evidence": [{
                "quote": _short(e.get("quote"), 350),
                "evidence_type": e.get("evidence_type"),
            } for e in evidence[:1]],
        })

    compact_checks = [{
        "canonical_claim": _short(fc.get("canonical_claim"), 500),
        "verdict": fc.get("verdict"),
        "explanation": _short(fc.get("explanation"), 500),
        "confidence": fc.get("confidence"),
        "supporting_source_ids": [str(x) for x in (fc.get("supporting_source_ids") or [])][:10],
        "contradicting_source_ids": [str(x) for x in (fc.get("contradicting_source_ids") or [])][:10],
        "missing_information": [_short(x, 200) for x in (fc.get("missing_information") or [])][:5],
    } for fc in fact_checks[:150]]

    if hasattr(research_brief, "model_dump"):
        research_brief = research_brief.model_dump()

    context = {
        "original_question": _short(query, 3000),
        "research_brief": research_brief,
        "source_summary": {
            "total_sources": len(sources),
            "included": len(compact_sources),
            "sources": compact_sources,
        },
        "claim_summary": {
            "total_claims": len(claims),
            "included": len(compact_claims),
            "claims": compact_claims,
        },
        "fact_check_summary": {
            "total_fact_checks": len(fact_checks),
            "included": len(compact_checks),
            "verdict_counts": {
                v: sum(1 for x in fact_checks if x.get("verdict") == v)
                for v in ("supported", "contradicted", "insufficient_evidence")
            },
            "fact_checks": compact_checks,
        },
    }
    return "Evaluate this research job. Included records are compact summaries.\n" + json.dumps(
        context, separators=(",", ":"), default=str
    )
