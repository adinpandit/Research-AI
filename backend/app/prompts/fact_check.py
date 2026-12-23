import json

CLAIM_MATCHING_SYSTEM_PROMPT = """
You are a research claim-matching analyst.
Identify claims discussing the same underlying fact or measurable proposition.
Group only genuinely comparable claims. Consider geography, time period,
population, definitions, units and methodology. Do not group unrelated
opinions or predictions. Every group must contain at least two distinct
claim IDs from at least two distinct sources. Do not invent IDs or place a
claim in multiple groups. Leave uncertain claims ungrouped. Return a concise
canonical claim. Return only structured output.
"""

def build_claim_matching_prompt(claims: list[dict]) -> str:
    compact = [{
        "claim_id": str(x["claim_id"] if "claim_id" in x else x["id"]),
        "claim": str(x["claim"])[:700],
        "category": x.get("category"),
        "source_id": str(x["source_id"]),
    } for x in claims]
    return ("Identify genuinely comparable cross-source claims.\n"
            + json.dumps(compact, separators=(",", ":"), default=str))

FACT_CHECK_SYSTEM_PROMPT = """
You are an expert research fact-checking analyst. Evaluate each supplied
cross-source claim group using only supplied quotations and source information.
supported means adequate evidence supports the proposition. contradicted means
credible supplied evidence directly conflicts. Use insufficient_evidence when
evidence is inadequate, ambiguous or incomplete. Absence of evidence is not
proof of contradiction. Consider differences in methodology, definitions,
periods and geography. Do not invent facts or use outside knowledge. Do not
assume different URLs are independent. Source IDs must belong to the supplied
group; never put a source in both supporting and contradicting lists.
Confidence is confidence in the assessment, not probability of truth.
Return exactly one verdict per group. Allowed verdicts: supported,
contradicted, insufficient_evidence. Return only structured output.
"""

def build_fact_check_prompt(groups: list[dict]) -> str:
    compact_groups = []
    for group in groups:
        compact_claims = []
        for claim in group.get("claims", []):
            evidence = claim.get("evidence") or []
            if isinstance(evidence, dict):
                evidence = [evidence]
            compact_claims.append({
                "claim_id": str(claim.get("claim_id") if "claim_id" in claim else claim.get("id")),
                "claim": str(claim.get("claim", ""))[:700],
                "category": claim.get("category"),
                "source_id": str(claim.get("source_id")),
                "source_title": str(claim.get("source_title", ""))[:200],
                "source_url": str(claim.get("source_url", ""))[:500],
                "evidence": [{
                    "quote": str(e.get("quote", ""))[:500],
                    "evidence_type": e.get("evidence_type"),
                } for e in evidence[:2]],
            })
        compact_groups.append({
            "group_id": str(group["group_id"] if "group_id" in group else group["id"]),
            "canonical_claim": str(group["canonical_claim"])[:700],
            "claims": compact_claims,
        })
    return ("Evaluate each cross-source claim group. Return one verdict per group.\n"
            + json.dumps(compact_groups, separators=(",", ":"), default=str))
