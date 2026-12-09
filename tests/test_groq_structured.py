
import os
from time import perf_counter

from dotenv import load_dotenv
from groq import Groq

from models.schemas import SkillRoutingOutput


# ==========================================
# CONFIGURATION
# ==========================================

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

MODEL = "openai/gpt-oss-120b"


# ==========================================
# STRUCTURED OUTPUT GENERATION
# ==========================================

def route_request(user_request):

    start = perf_counter()

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": """
You are a skill router for a restaurant
wine cellar assistant.

Available skills:

- wine_pairing:
  Wine recommendations, food pairing,
  wine preferences and budget.

- inventory_management:
  Stock quantities, low stock alerts,
  maturity and financial margins.

- supplier_order:
  Restocking plans and supplier orders.

Return a structured routing decision.

Rules:
- Select the most appropriate skill.
- Use clarification_required when the
  user's intention is unclear.
- Use out_of_scope for unrelated requests.
- Set skill to null when no skill is selected.
- Set clarification_question to null unless
  clarification is required.
- Ask clarification questions in the
  user's language.
"""
            },
            {
                "role": "user",
                "content": user_request
            }
        ],
        temperature=0,
        reasoning_effort="low",
        max_completion_tokens=1024,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "skill_routing",
                "strict": False,
                "schema": (
                    SkillRoutingOutput.model_json_schema()
                )
            }
        }
    )

    duration = perf_counter() - start

    content = response.choices[0].message.content

    # Validate response with Pydantic

    result = SkillRoutingOutput.model_validate_json(
        content
    )

    return result, duration


# ==========================================
# TEST CASES
# ==========================================

test_cases = [
    {
        "request": "Quel vin conseiller avec un saumon grille ?",
        "expected_status": "selected",
        "expected_skill": "wine_pairing"
    },
    {
        "request": "Quels vins sont en rupture de stock ?",
        "expected_status": "selected",
        "expected_skill": "inventory_management"
    },
    {
        "request": "Prepare une commande fournisseur.",
        "expected_status": "selected",
        "expected_skill": "supplier_order"
    },
    {
        "request": "Quelle est la capitale du Japon ?",
        "expected_status": "out_of_scope",
        "expected_skill": None
    },
    {
        "request": "Peux-tu m'aider ?",
        "expected_status": "clarification_required",
        "expected_skill": None
    }
]


# ==========================================
# RUN TESTS
# ==========================================

def main():

    passed = 0
    durations = []

    for index, case in enumerate(test_cases, 1):

        print("\n" + "=" * 50)
        print(f"TEST {index}")
        print("=" * 50)

        print("Request:", case["request"])

        try:

            result, duration = route_request(
                case["request"]
            )

            durations.append(duration)

            print("\nStructured response:")

            print(
                result.model_dump_json(indent=4)
            )

            print(
                f"\nResponse time: {duration:.2f} seconds"
            )

            assert (
                result.status == case["expected_status"]
            ), "Incorrect routing status"

            assert (
                result.skill == case["expected_skill"]
            ), "Incorrect skill"

            if result.status == "clarification_required":

                assert result.clarification_question, (
                    "Missing clarification question"
                )

            else:

                assert result.clarification_question is None

            passed += 1

            print("PASS")

        except Exception as error:

            print(
                f"FAIL: {type(error).__name__}: {error}"
            )

    print("\n" + "=" * 50)
    print("GROQ STRUCTURED OUTPUT EVALUATION")
    print("=" * 50)

    print(f"Passed: {passed}/{len(test_cases)}")

    print(
        f"Accuracy: {passed / len(test_cases) * 100:.1f}%"
    )

    if durations:

        print(
            "Average response time: "
            f"{sum(durations) / len(durations):.2f} seconds"
        )

        print(
            f"Total response time: {sum(durations):.2f} seconds"
        )


if __name__ == "__main__":
    main()
