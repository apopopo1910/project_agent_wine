
import os
import json

from time import perf_counter

from dotenv import load_dotenv
from groq import Groq

from models.schemas import ToolCall
from harness.tool_registry import build_tool_registry


# ==========================================
# CONFIGURATION
# ==========================================

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

MODEL = "openai/gpt-oss-120b"

MAX_ITERATIONS = 6
MAX_TOOL_CALLS = 10

registry = build_tool_registry()


# ==========================================
# AVAILABLE TOOLS
# ==========================================

allowed_tools = {
    "check_stock",
    "get_low_stock_wines",
    "calculate_margin",
    "get_wine_details",
    "get_dish_details",
    "search_wines",
    "get_maturity_alerts"
}

tools = registry.get_tool_specs(
    allowed_tools=allowed_tools,
    allow_write=False
)


# ==========================================
# GROQ TOOL CALLING LOOP
# ==========================================

def run_agent(user_request):

    messages = [
        {
            "role": "system",
            "content": """
You are a restaurant wine cellar assistant.

Use the available tools to retrieve accurate
information from the restaurant database.

Rules:

- Never invent wine names, prices or quantities.
- Retrieve business information using tools.
- Respect the user's budget and stock constraints.
- Before requesting clarification, check whether
  the information can be retrieved using tools.
- Answer in the user's language.
- Provide a final answer based on tool results.
"""
        },
        {
            "role": "user",
            "content": user_request
        }
    ]

    tool_results = []

    tool_call_count = 0

    total_tokens = 0

    start = perf_counter()

    for iteration in range(1, MAX_ITERATIONS + 1):

        print(f"\nLLM iteration {iteration}")

        llm_start = perf_counter()

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0,
            reasoning_effort="low",
            max_completion_tokens=2048
        )

        llm_duration = perf_counter() - llm_start

        print(
            f"LLM response time: {llm_duration:.2f} s"
        )

        if response.usage:
            total_tokens += response.usage.total_tokens

        choice = response.choices[0]

        if choice.finish_reason == "length":
            raise RuntimeError(
                "LLM response was truncated."
            )

        assistant = choice.message

        # ==================================
        # FINAL RESPONSE
        # ==================================

        if not assistant.tool_calls:

            answer = (assistant.content or "").strip()

            if not answer:
                raise RuntimeError(
                    "Empty final response."
                )

            return {
                "answer": answer,
                "tool_results": tool_results,
                "iterations": iteration,
                "tool_calls": tool_call_count,
                "total_tokens": total_tokens,
                "duration": perf_counter() - start
            }

        # ==================================
        # CHECK TOOL CALL LIMIT
        # ==================================

        if (
            tool_call_count + len(assistant.tool_calls)
            > MAX_TOOL_CALLS
        ):
            raise RuntimeError(
                "Maximum tool calls reached."
            )

        # ==================================
        # STORE ASSISTANT MESSAGE
        # ==================================

        messages.append({
            "role": "assistant",
            "content": assistant.content or "",
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments
                    }
                }
                for call in assistant.tool_calls
            ]
        })

        # ==================================
        # EXECUTE TOOLS
        # ==================================

        for call in assistant.tool_calls:

            tool_call_count += 1

            arguments = json.loads(
                call.function.arguments
            )

            print(f"\nTool: {call.function.name}")
            print(f"Arguments: {arguments}")

            tool_call = ToolCall(
                tool_name=call.function.name,
                arguments=arguments
            )

            # Execute through our Tool Registry

            result = registry.execute(
                call=tool_call,
                allowed_tools=allowed_tools,
                allow_write=False
            )

            tool_results.append(result)

            print(f"Success: {result.success}")

            print(
                "Tool execution time: "
                f"{result.execution_time_ms:.2f} ms"
            )

            if not result.success:
                print(
                    "Tool error:",
                    result.error_message
                )

            # Return tool result to Groq

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": result.model_dump_json()
            })

    raise RuntimeError(
        "Maximum LLM iterations reached."
    )


# ==========================================
# TEST CASES
# ==========================================

test_cases = [
    {
        "request": (
            "Combien de bouteilles du vin numero 1 "
            "avons-nous en stock ?"
        ),
        "expected_tool": "check_stock"
    },
    {
        "request": (
            "Quels vins ont atteint leur "
            "seuil minimum de stock ?"
        ),
        "expected_tool": "get_low_stock_wines"
    },
    {
        "request": (
            "Quelle marge faisons-nous "
            "sur le vin numero 1 ?"
        ),
        "expected_tool": "calculate_margin"
    },
    {
        "request": (
            "Quel vin conseiller avec un bar au "
            "beurre blanc pour 40 euros maximum ?"
        ),
        "expected_tool": "search_wines"
    }
]


# ==========================================
# RUN TESTS
# ==========================================

def main():

    passed = 0
    durations = []

    for index, case in enumerate(test_cases, 1):

        print("\n" + "=" * 60)
        print(f"TEST {index}")
        print("=" * 60)

        print("Request:", case["request"])

        try:

            result = run_agent(case["request"])

            durations.append(result["duration"])

            print("\nFinal response:")
            print(result["answer"])

            print("\nPerformance:")

            print(
                f"Duration: {result['duration']:.2f} s"
            )

            print(
                f"LLM iterations: {result['iterations']}"
            )

            print(
                f"Tool calls: {result['tool_calls']}"
            )

            print(
                f"Total tokens: {result['total_tokens']}"
            )

            successful_tools = {
                tool_result.tool_name
                for tool_result in result["tool_results"]
                if tool_result.success
            }

            assert (
                case["expected_tool"] in successful_tools
            ), "Expected tool was not successfully executed."

            assert all(
                tool_result.success
                for tool_result in result["tool_results"]
            ), "At least one tool execution failed."

            # Validate selected business data

            if index == 1:

                stock_result = next(
                    r for r in result["tool_results"]
                    if r.tool_name == "check_stock"
                    and r.success
                )

                assert stock_result.data["wine_id"] == 1
                assert stock_result.data["stock_quantity"] == 9

            elif index == 2:

                stock_result = next(
                    r for r in result["tool_results"]
                    if r.tool_name == "get_low_stock_wines"
                    and r.success
                )

                wines = stock_result.data["wines"]

                assert len(wines) == 13

                assert sum(
                    wine["stock_quantity"] == 0
                    for wine in wines
                ) == 5

            elif index == 3:

                margin_result = next(
                    r for r in result["tool_results"]
                    if r.tool_name == "calculate_margin"
                    and r.success
                )

                assert margin_result.data["wine_id"] == 1
                assert margin_result.data["gross_profit"] == 20

            elif index == 4:

                search_results = [
                    r for r in result["tool_results"]
                    if r.tool_name == "search_wines"
                    and r.success
                ]

                wines = [
                    wine
                    for r in search_results
                    for wine in r.data["wines"]
                ]

                assert wines, "No wine found."

                assert all(
                    wine["selling_price"] <= 40
                    and wine["stock_quantity"] > 0
                    for wine in wines
                ), "Budget or stock constraint violated."

            passed += 1

            print("\nPASS")

        except Exception as error:

            print(
                f"\nFAIL: {type(error).__name__}: {error}"
            )

    print("\n" + "=" * 60)
    print("GROQ TOOL CALLING EVALUATION")
    print("=" * 60)

    print(f"Passed: {passed}/{len(test_cases)}")

    print(
        f"Accuracy: {passed / len(test_cases) * 100:.1f}%"
    )

    if durations:

        print(
            "Average response time: "
            f"{sum(durations) / len(durations):.2f} s"
        )

        print(
            f"Total response time: {sum(durations):.2f} s"
        )


if __name__ == "__main__":
    main()
