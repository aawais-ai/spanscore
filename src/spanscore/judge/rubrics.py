"""Judge prompts.

Every rubric asks for a single JSON object and uses an anchored scale —
each level is defined in words, never "rate 0-100". Anchors are what make
scores comparable across runs and across judges; they are also what a human
labeller sees during calibration, so judge and human score the same rubric.
"""

from __future__ import annotations

SYSTEM = (
    "You are a strict, consistent evaluator. Judge only what is asked, using the "
    "anchored scale exactly as defined. Answer with a single JSON object and nothing else."
)

FAITHFULNESS = """\
Below are a CONTEXT (retrieved documents) and an ANSWER produced from it.

Decompose the ANSWER into its atomic factual claims. For each claim, decide whether it is
supported by the CONTEXT alone (world knowledge does not count). Then respond with JSON:

{{"claims": <total number of claims>, "unsupported": <number not supported>, \
"score": <fraction supported, 0 to 1>, "reasoning": "<one line per unsupported claim>"}}

CONTEXT:
{context}

ANSWER:
{answer}
"""

ANSWER_CORRECTNESS = """\
Below are a QUESTION, a REFERENCE answer (ground truth), and a CANDIDATE answer.
Score the CANDIDATE against the REFERENCE on this anchored 1-5 scale:

5 - Fully correct: every fact in the REFERENCE is present and nothing contradicts it.
4 - Correct with gaps: no contradictions, but a secondary fact from the REFERENCE is missing.
3 - Partially correct: the main fact is right, but a material detail is wrong or missing.
2 - Mostly wrong: touches the right topic but the main fact is wrong or unanswered.
1 - Wrong or unrelated: contradicts the REFERENCE or does not address the question.

Respond with JSON: {{"score": <1-5>, "reasoning": "<one sentence>"}}

QUESTION:
{question}

REFERENCE:
{reference}

CANDIDATE:
{candidate}
"""

GOAL_DRIFT = """\
Below are a USER GOAL and the sequence of STEPS an agent took (tool calls with arguments).
Score how well the steps stay in service of the goal on this anchored 1-5 scale:

5 - Every step clearly serves the goal.
4 - One step is redundant or unnecessary, but nothing is off-goal.
3 - A minor detour: one or two steps pursue something the user did not ask for.
2 - Substantial drift: several steps pursue a different objective.
1 - The trajectory abandons the goal.

Respond with JSON: {{"score": <1-5>, "reasoning": "<one sentence>"}}

USER GOAL:
{goal}

STEPS:
{steps}
"""
