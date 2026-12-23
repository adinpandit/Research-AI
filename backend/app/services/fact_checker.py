import asyncio
from uuid import uuid4

from app.services.llm import OpenAIService


class FactCheckerService:

    def __init__(
        self,
        llm_service: OpenAIService,
    ):

        self.llm_service = llm_service

    async def check_claims(
        self,
        claims: list[dict],
    ) -> dict:

        if not claims:

            return {
                "groups": [],
                "checks": [],
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            }
        
        # Prepare claims for matching

        prepared_claims = []

        valid_claim_ids = set()

        claims_by_id = {}

        for claim in claims:

            claim_id = str(claim["id"])

            valid_claim_ids.add(claim_id)

            claims_by_id[claim_id] = claim

            prepared_claims.append(
                {
                    "claim_id": claim_id,
                    "claim": claim["claim"],
                    "category": claim["category"],
                    "source_id": str(claim["source_id"]),
                }
            )

        # Match semantically similar claims

        matching_result = await self.llm_service.group_claims(
            prepared_claims
        )

        matched_groups = matching_result["extraction"].groups

        groups = []

        assigned_claim_ids = set()

        for matched_group in matched_groups:

            group_claim_ids = list(
                dict.fromkeys(
                    str(claim_id)
                    for claim_id in matched_group.claim_ids
                )
            )

            # Reject unknown claim IDs.

            if any(
                claim_id not in valid_claim_ids
                for claim_id in group_claim_ids
            ):
                continue

            # Prevent a claim from appearing in multiple groups.

            if any(
                claim_id in assigned_claim_ids
                for claim_id in group_claim_ids
            ):
                continue

            group_claims = [
                claims_by_id[claim_id]
                for claim_id in group_claim_ids
            ]

            source_ids = {
                str(claim["source_id"])
                for claim in group_claims
            }

            # A cross-source group must contain at least
            # two distinct sources.

            if len(source_ids) < 2:
                continue

            group_id = uuid4()

            groups.append(
                {
                    "id": group_id,
                    "canonical_claim": matched_group.canonical_claim,
                    "claim_ids": [
                        claim["id"]
                        for claim in group_claims
                    ],
                    "source_ids": list(source_ids),
                    "claims": [
                        {
                            "claim_id": str(claim["id"]),
                            "claim": claim["claim"],
                            "category": claim["category"],
                            "source_id": str(claim["source_id"]),
                            "source_title": claim["source_title"],
                            "source_url": claim["source_url"],
                            "evidence": claim["evidence"],
                        }
                        for claim in group_claims
                    ],
                }
            )

            assigned_claim_ids.update(group_claim_ids)

        # Keep unmatched claims as individual groups

        for claim in claims:

            claim_id = str(claim["id"])

            if claim_id in assigned_claim_ids:
                continue

            assigned_claim_ids.add(claim_id)

            group_id = uuid4()

            groups.append(
                {
                    "id": group_id,
                    "canonical_claim": claim["claim"],
                    "claim_ids": [claim["id"]],
                    "source_ids": [
                        str(claim["source_id"])
                    ],
                    "claims": [
                        {
                            "claim_id": claim_id,
                            "claim": claim["claim"],
                            "category": claim["category"],
                            "source_id": str(claim["source_id"]),
                            "source_title": claim["source_title"],
                            "source_url": claim["source_url"],
                            "evidence": claim["evidence"],
                        }
                    ],
                }
            )

        # Prepare groups for fact checking

        groups_for_checking = [
            {
                "group_id": str(group["id"]),
                "canonical_claim": group["canonical_claim"],
                "claims": group["claims"],
            }
            for group in groups
        ]

        # Compare evidence across groups (batch to avoid exceeding
        # structured output item/token limits on large claim sets)

        batch_size = 25
        batches = [
            groups_for_checking[i : i + batch_size]
            for i in range(0, len(groups_for_checking), batch_size)
        ]

        if len(batches) == 1:
            checking_results = [
                await self.llm_service.check_facts(batches[0])
            ]
        else:
            semaphore = asyncio.Semaphore(5)

            async def check_batch(batch):
                async with semaphore:
                    return await self.llm_service.check_facts(batch)

            checking_results = await asyncio.gather(
                *[check_batch(batch) for batch in batches]
            )

        all_checks = [
            check
            for result in checking_results
            for check in result["extraction"].checks
        ]

        valid_group_ids = {
            str(group["id"])
            for group in groups
        }

        groups_by_id = {
            str(group["id"]): group
            for group in groups
        }

        validated_checks = []

        processed_group_ids = set()

        for check in all_checks:

            group_id = str(check.group_id)

            if group_id not in valid_group_ids:
                continue

            if group_id in processed_group_ids:
                continue

            processed_group_ids.add(group_id)

            group = groups_by_id[group_id]

            valid_source_ids = {
                str(source_id)
                for source_id in group["source_ids"]
            }

            supporting_ids = [
                source_id
                for source_id in check.supporting_source_ids
                if str(source_id) in valid_source_ids
            ]

            supporting_set = {
                str(source_id)
                for source_id in supporting_ids
            }

            contradicting_ids = [
                source_id
                for source_id in check.contradicting_source_ids
                if (
                    str(source_id) in valid_source_ids
                    and str(source_id) not in supporting_set
                )
            ]

            validated_checks.append(
                {
                    "group_id": group["id"],
                    "verdict": check.verdict,
                    "explanation": check.explanation,
                    "confidence": check.confidence,
                    "supporting_source_ids": supporting_ids,
                    "contradicting_source_ids": contradicting_ids,
                    "missing_information": check.missing_information,
                }
            )

        # Add fallback verdicts for missing responses

        for group in groups:

            group_id = str(group["id"])

            if group_id in processed_group_ids:
                continue

            validated_checks.append(
                {
                    "group_id": group["id"],
                    "verdict": "insufficient_evidence",
                    "explanation": (
                        "The fact checker did not return "
                        "a valid verdict for this group."
                    ),
                    "confidence": 0.0,
                    "supporting_source_ids": [],
                    "contradicting_source_ids": [],
                    "missing_information": [
                        "A valid fact-check assessment is required."
                    ],
                }
            )

        return {
            "groups": groups,
            "checks": validated_checks,
            "input_tokens": (
                (matching_result.get("input_tokens") or 0)
                + sum(
                    result.get("input_tokens") or 0
                    for result in checking_results
                )
            ),
            "output_tokens": (
                (matching_result.get("output_tokens") or 0)
                + sum(
                    result.get("output_tokens") or 0
                    for result in checking_results
                )
            ),
            "total_tokens": (
                (matching_result.get("total_tokens") or 0)
                + sum(
                    result.get("total_tokens") or 0
                    for result in checking_results
                )
            ),
        }