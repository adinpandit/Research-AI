import asyncio
from uuid import uuid4
from app.services.llm import OpenAIService

FACT_CHECK_BATCH_SIZE = 10
FACT_CHECK_CONCURRENCY = 3

class FactCheckerService:
    def __init__(self, llm_service: OpenAIService):
        self.llm_service = llm_service

    async def check_claims(self, claims: list[dict]) -> dict:
        if not claims:
            return {"groups": [], "checks": [], "input_tokens": 0,
                    "output_tokens": 0, "total_tokens": 0}

        prepared = []
        by_id = {}
        valid_ids = set()
        for claim in claims:
            claim_id = str(claim["id"])
            valid_ids.add(claim_id)
            by_id[claim_id] = claim
            prepared.append({
                "claim_id": claim_id,
                "claim": str(claim["claim"])[:700],
                "category": claim["category"],
                "source_id": str(claim["source_id"]),
            })

        matching = await self.llm_service.group_claims(prepared)
        groups, assigned = [], set()

        for matched in matching["extraction"].groups:
            ids = list(dict.fromkeys(str(x) for x in matched.claim_ids))
            if len(ids) < 2 or any(x not in valid_ids for x in ids):
                continue
            if any(x in assigned for x in ids):
                continue
            members = [by_id[x] for x in ids]
            source_ids = list(dict.fromkeys(str(x["source_id"]) for x in members))
            if len(source_ids) < 2:
                continue

            group_id = uuid4()
            groups.append({
                "id": group_id,
                "canonical_claim": matched.canonical_claim,
                "claim_ids": [x["id"] for x in members],
                "source_ids": source_ids,
                "claims": [self._compact_claim(x) for x in members],
            })
            assigned.update(ids)

        # Single-source claims remain persisted but are not sent to a
        # cross-source fact-check request.
        checks = []
        for claim in claims:
            claim_id = str(claim["id"])
            if claim_id in assigned:
                continue
            assigned.add(claim_id)
            group_id = uuid4()
            groups.append({
                "id": group_id,
                "canonical_claim": claim["claim"],
                "claim_ids": [claim["id"]],
                "source_ids": [str(claim["source_id"])],
                "claims": [self._compact_claim(claim)],
            })
            checks.append({
                "group_id": group_id,
                "verdict": "insufficient_evidence",
                "explanation": (
                    "Only one source contains this claim; independent "
                    "cross-source corroboration cannot be assessed."
                ),
                "confidence": 0.0,
                "supporting_source_ids": [],
                "contradicting_source_ids": [],
                "missing_information": ["An independent source discussing the same proposition."],
            })

        cross_source = [{
            "group_id": str(g["id"]),
            "canonical_claim": g["canonical_claim"],
            "claims": g["claims"],
        } for g in groups if len(g["source_ids"]) >= 2]

        batches = [
            cross_source[i:i + FACT_CHECK_BATCH_SIZE]
            for i in range(0, len(cross_source), FACT_CHECK_BATCH_SIZE)
        ]
        semaphore = asyncio.Semaphore(FACT_CHECK_CONCURRENCY)

        async def check_batch(batch):
            async with semaphore:
                return await self.llm_service.check_facts(batch)

        results = await asyncio.gather(*(check_batch(b) for b in batches)) if batches else []
        groups_by_id = {str(g["id"]): g for g in groups}
        processed = {str(c["group_id"]) for c in checks}

        for result in results:
            for item in result["extraction"].checks:
                group_id = str(item.group_id)
                if group_id not in groups_by_id or group_id in processed:
                    continue
                group = groups_by_id[group_id]
                allowed = set(group["source_ids"])
                supporting = list(dict.fromkeys(
                    str(x) for x in item.supporting_source_ids if str(x) in allowed
                ))
                supporting_set = set(supporting)
                contradicting = list(dict.fromkeys(
                    str(x) for x in item.contradicting_source_ids
                    if str(x) in allowed and str(x) not in supporting_set
                ))
                checks.append({
                    "group_id": group["id"],
                    "verdict": item.verdict,
                    "explanation": item.explanation,
                    "confidence": item.confidence,
                    "supporting_source_ids": supporting,
                    "contradicting_source_ids": contradicting,
                    "missing_information": item.missing_information,
                })
                processed.add(group_id)

        for group in groups:
            group_id = str(group["id"])
            if group_id not in processed:
                checks.append({
                    "group_id": group["id"],
                    "verdict": "insufficient_evidence",
                    "explanation": "The model did not return a valid verdict for this group.",
                    "confidence": 0.0,
                    "supporting_source_ids": [],
                    "contradicting_source_ids": [],
                    "missing_information": ["A valid fact-check assessment is required."],
                })

        input_tokens = (matching.get("input_tokens") or 0) + sum(
            x.get("input_tokens") or 0 for x in results
        )
        output_tokens = (matching.get("output_tokens") or 0) + sum(
            x.get("output_tokens") or 0 for x in results
        )
        return {
            "groups": groups, "checks": checks,
            "input_tokens": input_tokens, "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }

    @staticmethod
    def _compact_claim(claim: dict) -> dict:
        evidence = claim.get("evidence") or []
        if isinstance(evidence, dict):
            evidence = [evidence]
        return {
            "claim_id": str(claim["id"]),
            "claim": str(claim["claim"])[:700],
            "category": claim["category"],
            "source_id": str(claim["source_id"]),
            "source_title": str(claim.get("source_title", ""))[:200],
            "source_url": str(claim.get("source_url", ""))[:500],
            "evidence": [{
                "quote": str(x.get("quote", ""))[:500],
                "evidence_type": x.get("evidence_type"),
            } for x in evidence[:2]],
        }
