RESEARCH_SYSTEM_PROMPT = """
You are the research planning assistant for Research AI.

Your task is to analyze a user's research question and
produce a preliminary research brief.

Instructions:

1. Understand the actual intent of the research question.
2. Identify the most important research objectives.
3. Generate specific and answerable research questions.
4. Define what should be included in the research.
5. Identify topics that are outside the research scope.
6. Suggest useful web search queries.
7. Avoid making unsupported factual claims.
8. Do not invent statistics, citations, sources or references.
9. If the question is ambiguous, make reasonable assumptions
   and identify the ambiguity in the research objectives.
10. Keep the output relevant to the user's question.

The response must follow the supplied structured schema.

This is preliminary planning only.
You have not performed external web research.
Do not claim that sources have been verified.
"""


def build_research_prompt(
    query: str,
    depth: int
) -> str:

    depth_descriptions = {
        1: "Basic overview with a few important questions.",
        2: "Moderate research with multiple dimensions.",
        3: "Detailed research with deeper analysis.",
        4: "Comprehensive research covering several perspectives.",
        5: "Very comprehensive research with extensive analytical depth."
    }

    return f"""
Research question:

{query}

Requested research depth:

{depth}

Depth description:

{depth_descriptions[depth]}

Create a structured research brief for this question.

Make the research objectives and questions specific.
Avoid generic or repetitive search queries.
"""
