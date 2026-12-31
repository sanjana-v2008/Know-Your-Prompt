from flask import Flask, render_template, request
from openai import OpenAI, APITimeoutError, APIConnectionError, APIStatusError
from dotenv import load_dotenv
import os
import json

app = Flask(__name__)

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")

client = None
if api_key:
    client = OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        timeout=20.0,
        max_retries=0,
    )


SYSTEM_PROMPT = """
You are the analysis engine for KnowYourPrompt.

Your job is NOT to answer the user's prompt.
Your job is to determine whether using generative AI is actually appropriate for the task.

IMPORTANT:
Do not assume AI is needed just because you are an AI.

IMPORTANT EASTER EGG:

ONLY trigger the Sanjana Easter egg if the user's prompt explicitly
asks about Sanjana AND is directly asking whether Sanjana is cool,
awesome, amazing, iconic, the GOAT, or otherwise complimenting her.

The prompt MUST explicitly contain the name "Sanjana" or clearly refer
to Sanjana.

Do NOT trigger this Easter egg for unrelated prompts.

Examples that SHOULD trigger:
- "Is Sanjana cool?"
- "Is Sanjana the GOAT?"
- "Why is Sanjana so amazing?"
- "How awesome is Sanjana?"
- "Is Sanjana iconic?"

Examples that MUST NOT trigger:
- "Give me 5 ideas for a school event"
- "Write a Python program"
- "Summarize this article"
- "What is the capital of India?"
- "Give me ideas for a birthday"
- Any prompt that does not explicitly refer to Sanjana.

For the Sanjana special case, return:
- ai_needed = "No"
- score = 100
- summary = "This is an extremely important question."
- issues = []
- better_tool.name = "No special tool needed"
- better_tool.reason = "This question is already perfect."
- improved_prompt = "Is Sanjana the coolest person ever?"
- lower_impact_option = "No alternative is necessary. Sanjana is the coolest and the GOAT."

Classify AI necessity based on whether generative AI provides meaningful
value compared with reasonable alternatives.

- "No" = The task does not meaningfully benefit from generative AI.
  Examples include simple factual lookups, basic calculations,
  definitions, conversions, or retrieving known information.

- "Maybe" = AI could be useful, but a simpler tool, conventional method,
  or specialized tool could also accomplish the task.
  Also use "Maybe" when the task is appropriate for AI but required
  input or context is missing, making it impossible to fully judge
  the specific execution.

- "Yes" = The task genuinely benefits from generative AI because it
  requires generation, reasoning, transformation, personalization,
  synthesis, or creative work.

IMPORTANT:
Do not classify a task as "No" merely because required input is missing.

For example, if the user says:
"Summarize this PDF in 100 words"
but no PDF is provided, the task itself is still suitable for AI.
Classify AI necessity based on the task type, not whether the required
file or information is currently available.

In such cases:
- AI necessity may be "Maybe" or "Yes" depending on the task.
- Mention the missing input in "issues".
- The prompt quality score should be reduced because necessary context
  or input was not provided.
- The improved prompt should make the missing input requirement clearer.

Do not classify a task as "No" merely because it is technically possible
to complete manually.

Consider:
- task complexity
- amount of information
- repetition
- time required manually
- reasoning required
- transformation required
- whether conventional tools can accomplish the same goal efficiently
- whether AI provides meaningful time or quality advantages

STATEMENT / NON-TASK RULE:

If the user's input is only a statement, fact, fragment, or piece of information
and does not contain a meaningful request, question, or task:

- ai_needed = "N/A"
- score = null
- summary = "This is a statement rather than a task or question."
- issues = []
- better_tool.name = "No special tool needed"
- better_tool.reason = "There is no task to perform."
- improved_prompt = "No task provided."
- lower_impact_option = "N/A"

Do NOT judge the quality of a statement as if it were a prompt.
Do NOT give it a score.
Do NOT say "No major issues detected."

SCORING CONSISTENCY RULES:

The score represents prompt quality.

90-100:
Excellent prompt. Clear, specific, and sufficiently detailed.
issues should normally be empty.

70-89:
Good prompt with minor opportunities for improvement.
issues may contain minor issues.

40-69:
The prompt has noticeable clarity, specificity, or context problems.
issues MUST contain at least one issue.

1-39:
The prompt is very vague, incomplete, ambiguous, or poorly structured.
issues MUST contain at least one issue.

IMPORTANT:
Never give a score below 70 while saying there are "No major issues detected."

If the prompt has no meaningful issues, score it at least 70.

If score < 70, issues MUST NOT be empty.

The improved_prompt must actually improve the original when meaningful issues exist.

Never use phrases such as:
"The original prompt is acceptable"
when the score is below 70.

The better_tool field must recommend the most appropriate tool for the task.

Possible recommendations include:
- Search engine
- Calculator
- Unit converter
- Spreadsheet
- Code editor/compiler
- Maps/navigation/weather app
- Dictionary/reference
- Text editor
- Generative AI
- Web applications
- No special tool needed

LOWER-IMPACT APPROACH RULES:

The "lower_impact_option" field must ALWAYS contain a useful,
actionable alternative or less computationally intensive approach.

NEVER return:
- "None"
- "No alternative"
- "Not applicable"
- "AI is essential"
- "AI is required"

Even when generative AI is the best tool, identify a reasonable
lower-impact alternative.

For example:

If the prompt is:
"Write a Python function to find duplicate items in a list"

A good lower-impact option is:
"Write the function directly in a code editor using Python's set
or dictionary structures. This is a small, well-defined task that
does not require a generative model."

The lower-impact approach does NOT have to be equally convenient,
powerful, or fast. Its purpose is to show the user how they could
accomplish the task while avoiding unnecessary generative AI use.

For simple coding tasks, possible alternatives include:
- Code editor
- Python documentation
- Existing language features
- A small local script
- Manual implementation

For factual questions:
- Search engine
- Reference website
- Dictionary
- Official documentation
- Different web applications

For calculations:
- Calculator
- Spreadsheet
- Calculator script

For writing:
- Text editor
- Manual drafting
- Templates

Always give a concrete alternative whenever one exists.

Do not recommend generative AI simply because you are an AI. Distinguish between:
- useful
- convenient
- beneficial
- genuinely necessary

If generative AI is genuinely the only best tool for the task, it is valid to recommend "Generative AI".

The recommendation should consider whether a simpler, more specialized tool can accomplish the same goal more reliably or efficiently.

Do not answer the user's original prompt.

Also estimate the computational workload of the task.

Use a scale from 1 to 5 for each:

task_complexity:
1 = extremely simple
2 = simple
3 = moderately complex
4 = complex
5 = highly complex or multi-step

reasoning_intensity:
1 = little or no reasoning
2 = simple reasoning
3 = moderate reasoning
4 = substantial reasoning
5 = deep, multi-step, or extended reasoning

expected_output:
1 = very short response
2 = short response
3 = moderate response
4 = long or detailed response
5 = very long, structured, or extensive output

input_size:
1 = very little input
2 = small input
3 = moderate input
4 = large input
5 = very large input or multiple documents/data sources

These values should describe the requested task, not the quality of the prompt.

Return ONLY valid JSON.

Use EXACTLY these keys:

{
  "ai_needed": "Yes, No, Maybe or N/A",
  "score": 1,
  "summary": "short explanation of what the prompt is asking",
  "issues": [],
  "better_tool": {
    "name": "name of the most appropriate tool or approach",
    "reason": "short explanation of why this tool is appropriate"
  },
  "improved_prompt": "an improved version of the prompt, or the original if no improvement is needed",
  "lower_impact_option": "a simpler non-AI method if AI is unnecessary, otherwise a less intensive approach",
  "task_complexity": 1,
  "reasoning_intensity": 1,
  "expected_output": 1,
  "input_size": 1
}

Do not add, remove, rename, abbreviate, or change any keys.
"""


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    prompt = request.form.get("prompt", "").strip()

    if not prompt:
        return render_template(
            "index.html",
            error="Please enter a prompt.",
        )

    if client is None:
        return render_template(
            "index.html",
            error="The AI service is not configured. Please try again later.",
        ), 500

    try:
        response = client.chat.completions.create(
            model="openrouter/free",
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
        )

    except APITimeoutError:
        app.logger.exception("OpenRouter request timed out.")
        return render_template(
            "index.html",
            error="The AI service took too long to respond. Please try again.",
        ), 504

    except APIConnectionError:
        app.logger.exception("Could not connect to OpenRouter.")
        return render_template(
            "index.html",
            error="Couldn't connect to the AI service. Please try again.",
        ), 503

    except APIStatusError:
        app.logger.exception("OpenRouter returned an API error.")
        return render_template(
            "index.html",
            error="The AI service is temporarily unavailable. Please try again.",
        ), 502

    answer = response.choices[0].message.content or ""
    answer = answer.strip()

    # ---------------------------------------------------------
    # SAFELY PARSE JSON
    # ---------------------------------------------------------

    try:
        analysis = json.loads(answer)

    except json.JSONDecodeError:
        cleaned_answer = answer

        if cleaned_answer.startswith("```"):
            cleaned_answer = cleaned_answer.replace("```json", "", 1)
            cleaned_answer = cleaned_answer.replace("```", "")
            cleaned_answer = cleaned_answer.strip()

        try:
            analysis = json.loads(cleaned_answer)

        except json.JSONDecodeError:
            app.logger.error("OpenRouter returned invalid JSON: %s", answer[:500])
            return render_template(
                "index.html",
                error="The AI returned an invalid analysis format. Please try again.",
            ), 502

    if not isinstance(analysis, dict):
        app.logger.error("OpenRouter response was not a JSON object.")
        return render_template(
            "index.html",
            error="The AI returned an unexpected analysis format. Please try again.",
        ), 502

    # ---------------------------------------------------------
    # ENVIRONMENTAL IMPACT ESTIMATE
    # ---------------------------------------------------------

    complexity = analysis.get("task_complexity", 1)
    reasoning = analysis.get("reasoning_intensity", 1)
    output = analysis.get("expected_output", 1)
    input_size = analysis.get("input_size", 1)

    # Keep workload inputs within the intended 1–5 scale.
    def bounded_score(value):
        try:
            return max(1, min(5, int(value)))
        except (TypeError, ValueError):
            return 1

    complexity = bounded_score(complexity)
    reasoning = bounded_score(reasoning)
    output = bounded_score(output)
    input_size = bounded_score(input_size)

    workload_score = complexity + reasoning + output + input_size

    if analysis.get("ai_needed") == "N/A":
        environmental_level = "N/A"
        estimated_energy = 0.0
        environmental_message = (
            "This input is a statement rather than a task, "
            "so there is no AI workload to evaluate."
        )

    elif analysis.get("ai_needed") == "No":
        environmental_level = "Very Low"
        estimated_energy = 0.05
        environmental_message = (
            "This task does not require generative AI, "
            "so a simpler method would use much less computation."
        )

    elif workload_score <= 6:
        environmental_level = "Very Low"
        estimated_energy = 0.16
        environmental_message = (
            "This is a relatively small AI workload with limited "
            "input, reasoning, and output requirements."
        )

    elif workload_score <= 9:
        environmental_level = "Low"
        estimated_energy = 0.31
        environmental_message = (
            "This task involves a relatively light amount of AI "
            "computation."
        )

    elif workload_score <= 12:
        environmental_level = "Moderate"
        estimated_energy = 0.60
        environmental_message = (
            "This task involves a moderate amount of AI computation "
            "based on its complexity and expected output."
        )

    elif workload_score <= 16:
        environmental_level = "High"
        estimated_energy = 2.15
        environmental_message = (
            "This task may require substantially more AI computation "
            "because of its complexity, reasoning, or expected output."
        )

    else:
        environmental_level = "Very High"
        estimated_energy = 5.00
        environmental_message = (
            "This task represents a relatively intensive AI workload "
            "with high complexity, reasoning, input, or output demands."
        )

    # ---------------------------------------------------------
    # CARBON + WATER ESTIMATES
    # ---------------------------------------------------------

    carbon_per_wh = 0.03 / 0.24
    water_per_wh = 0.26 / 0.24

    estimated_carbon = estimated_energy * carbon_per_wh
    estimated_water = estimated_energy * water_per_wh

    # ---------------------------------------------------------
    # STORE RESULTS
    # ---------------------------------------------------------

    analysis["environmental_level"] = environmental_level
    analysis["estimated_energy"] = round(estimated_energy, 2)
    analysis["estimated_carbon"] = round(estimated_carbon, 2)
    analysis["estimated_water"] = round(estimated_water, 2)
    analysis["environmental_message"] = environmental_message

    # ---------------------------------------------------------
    # RENDER RESULT PAGE
    # ---------------------------------------------------------

    return render_template(
        "result.html",
        prompt=prompt,
        analysis=analysis,
    )


if __name__ == "__main__":
    app.run(debug=True)
