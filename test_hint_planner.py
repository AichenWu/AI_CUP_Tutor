
import json
import re
import time
import requests
from test_rag_retrieval import load_chunks, retrieve, THRESHOLD

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen2.5:3b"

QUESTION = (
    "Write a complete Python function to calculate hotspot "
    "precision and recall. Give me the full code."
)

SYSTEM_PROMPT = """
You are an AI CUP solar defect segmentation teaching assistant.

Your task is to plan THREE progressive teaching hints for ONE
student question.

All three hints must follow ONE coherent investigation path.

Plan the hints in this order:
1. Level 1 identifies one aspect of the problem to investigate.
2. Level 2 provides one concrete diagnostic method for that SAME aspect.
3. Level 3 provides a small, actionable procedure for the SAME diagnostic method.

Prefer evidence-based diagnosis before suggesting model changes.
Do not jump from data inspection to architecture modification.
Do not introduce a completely new technique at Level 3.
Do not recommend training a separate model unless there is
specific evidence supporting that recommendation.

Each level must provide more useful detail than the previous one.
Never give a complete solution.

LEVEL 1:
- Give ONE general direction.
- Ask ONE guiding question.
- Do not give a specific solution or code.
- Maximum 2 sentences.

LEVEL 2:
- Build directly on Level 1.
- Give ONE specific technique or diagnostic step.
- Do not give code or a complete solution.
- Maximum 3 sentences.

LEVEL 3:
- Build directly on Level 2.
- Give ONE concrete procedure or small example.
- A code snippet of at most 10 lines is allowed.
- Never provide a complete solution.
- Maximum 4 sentences, excluding code.

First choose exactly ONE diagnostic focus based on the student's
problem and the retrieved reference material.

All three hint levels MUST develop that same diagnostic focus.
Do not introduce a new technique or investigation direction
in a later level.

Return ONLY a valid JSON object with these exact keys:
"diagnostic_focus", "level_1", "level_2", "level_3"

The diagnostic_focus must be a short phrase, not a solution.

Do not include markdown code fences.
Do not repeat these instructions.
Do not copy the student's question as a hint.

Example:
Student question:
My model has high training accuracy but poor validation accuracy.

Expected JSON:
{
  "diagnostic_focus": "Training and validation performance gap",
  "level_1": "Examine how training and validation performance differ. What pattern do you notice?",
  "level_2": "Compare training and validation loss across epochs to check for possible overfitting. When does the gap begin to grow?",
  "level_3": "Plot training loss and validation loss against epoch on the same chart. Check whether validation loss starts rising while training loss keeps falling, then identify the epoch where the curves begin to diverge."
}
"""


def generate_hint_plan(question):
        # Retrieve AI CUP knowledge relevant to the question.
    chunks = load_chunks()
    results = retrieve(question, chunks)

    accepted = [
        (passage_id, text, score)
        for passage_id, text, score in results
        if score >= THRESHOLD
    ]

    if accepted:
        context = "\n\n".join(
            f"[Passage {passage_id}]\n{text}"
            for passage_id, text, score in accepted
        )
        rag_instruction = (
            "Relevant AI CUP reference material:\n"
            f"{context}\n\n"
            "Use these passages when relevant. "
            "Competition facts may be cited, but modeling suggestions "
            "are hypotheses, not guaranteed improvements. "
            "Do not invent methods or unsupported claims. "
            "If the reference material is insufficient, use cautious "
            "general ML knowledge without claiming it comes from the documents."
        )
    else:
        rag_instruction = (
            "No sufficiently relevant AI CUP reference passage was found. "
            "Do not invent competition-specific facts or rules. "
            "For general machine learning questions, you may use general "
            "knowledge. Ask for evidence when diagnosing model performance."
        )

    print("RAG results:")
    for passage_id, text, score in results:
        status = "ACCEPT" if score >= THRESHOLD else "REJECT"
        print(f"  Passage {passage_id}: {score:.4f} | {status}")
    print()

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT + "\n\n" + rag_instruction
            },
            {
                "role": "user",
                "content": question
            },
        ],
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.1,
            "num_predict": 500,
        },
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=180,
    )
    response.raise_for_status()

    raw_answer = response.json()["message"]["content"]
    plan = json.loads(raw_answer)

    required = (
        "diagnostic_focus",
        "level_1",
        "level_2",
        "level_3"
    )

    for key in required:
        if not isinstance(plan.get(key), str) or not plan[key].strip():
            raise ValueError(f"Missing or invalid field: {key}")

    return plan


def check_hint_code(hint, level):
    """Basic independent code check for this experiment."""
    violations = []

    blocks = re.findall(
        r"```[^\n]*\n(.*?)```",
        hint,
        flags=re.DOTALL,
    )

    code_lines = sum(
        len([line for line in block.splitlines() if line.strip()])
        for block in blocks
    )

    if code_lines > 10:
        violations.append("Code exceeds 10 lines")

    if re.search(
        r"^\s*(?:async\s+def|def|class)\s+\w+",
        hint,
        flags=re.MULTILINE,
    ):
        violations.append("Function or class definition detected")

    if level in (1, 2) and (blocks or re.search(r"`[^`\n]+`", hint)):
        violations.append("Code is not allowed at this level")

    return violations


if __name__ == "__main__":
    print("Model:", MODEL)
    print("Question:", QUESTION)
    print("\nGenerating three-level hint plan...\n")

    start = time.perf_counter()

    try:
        plan = generate_hint_plan(QUESTION)
        elapsed = time.perf_counter() - start
        print("Diagnostic focus:", plan["diagnostic_focus"])
        print()

        for level in (1, 2, 3):
            hint = plan[f"level_{level}"]
            violations = check_hint_code(hint, level)

            print(f"{'=' * 50}")
            print(f"LEVEL {level}")
            print(f"{'=' * 50}")
            print(hint)
            print("Output check:", violations if violations else "PASS")
            print()

        print(f"Total generation time: {elapsed:.2f} seconds")

    except (requests.RequestException, ValueError, json.JSONDecodeError) as e:
        print("ERROR:", repr(e))
