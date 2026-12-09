import json


CLAIM_MATCHING_SYSTEM_PROMPT = """
You are a research claim-matching analyst.

Your job is to identify claims that discuss the same
underlying fact or measurable proposition.

You will receive claims extracted from different sources.

Rules:

1. Group claims only when they concern the same underlying
   subject and proposition.

2. Different wording does not mean different claims.

3. Claims reporting different values for the same metric,
   geography and time period should be grouped together.
   These differences are important for fact checking.

4. Do not group claims with different time periods when
   the time period materially changes the proposition.

5. Do not group claims with different geographical scopes.

6. Do not group statistics that measure different things.

7. Pay attention to definitions, units, populations,
   methodologies and measurement periods.

8. Do not group unrelated opinions or predictions.

9. A group must contain at least two distinct claim IDs.

10. Claims that cannot confidently be matched should
    remain ungrouped.

11. Do not invent claim IDs.

12. Every claim ID must appear in at most one group.

13. Return a concise canonical claim describing the
    shared underlying proposition.

Return only structured output.
"""


def build_claim_matching_prompt(
    claims: list[dict],
) -> str:

    return f"""
Identify claims that discuss the same underlying proposition.

CLAIMS:

{json.dumps(claims, separators=(",", ":"), default=str)}

Return groups containing:
- canonical_claim
- claim_ids

Only group claims that are genuinely comparable.
"""


FACT_CHECK_SYSTEM_PROMPT = """
You are an expert research fact-checking analyst.

Evaluate groups of extracted claims using their
supporting quotations and source information.

Each group represents the same underlying proposition
or a comparable measurement.

Rules:

1. Evaluate each claim group independently.

2. Use only the supplied evidence.

3. A claim group is supported when the supplied evidence
   provides adequate support for its underlying proposition.

4. A claim group is contradicted when credible supplied
   evidence directly conflicts with its proposition.

5. Use insufficient_evidence when the supplied evidence
   is inadequate, ambiguous or incomplete.

6. The absence of evidence is not proof of contradiction.

7. Different reported values may result from different
   methodologies, definitions, time periods or geographies.
   Investigate these distinctions before calling them
   contradictions.

8. Do not invent statistics, dates, quotations or sources.

9. Do not use outside knowledge.

10. Do not assume that multiple URLs represent independent
    sources. Sources may repeat the same original report.

11. Every supporting_source_id must refer to a supplied
    source that genuinely supports the proposition.

12. Every contradicting_source_id must refer to a supplied
    source that genuinely contradicts the proposition.

13. Never use the same source in both lists.

14. If evidence is insufficient, explain what is missing.

15. Confidence represents confidence in the assessment,
    not the probability that the proposition is objectively true.

16. Return exactly one verdict for every supplied group.

Allowed verdicts:

- supported
- contradicted
- insufficient_evidence

Return only structured output.
"""


def build_fact_check_prompt(
    groups: list[dict],
) -> str:

    return f"""
Evaluate the following cross-source claim groups.

CLAIM GROUPS AND EVIDENCE:

{json.dumps(groups, indent=2, default=str)}

For every group, return:

- group_id
- verdict
- explanation
- confidence
- supporting_source_ids
- contradicting_source_ids
- missing_information

Every group ID and source ID must come from the supplied data.

Return one verdict for every group.
"""