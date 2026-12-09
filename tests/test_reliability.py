
import json
import tempfile

from pathlib import Path

import httpx

from harness.guardrails import (
    Guardrails,
    GuardrailViolation
)

from harness.retry import RetryHandler
from harness.tracing import TraceLogger
from harness.tool_registry import build_tool_registry

from models.schemas import TaskState, ToolCall


guardrails = Guardrails()

registry = build_tool_registry()


# ==========================================
# TEST 1: AUTHORIZED TOOL
# ==========================================

print("\nTEST 1 - Authorized tool")

guardrails.validate_tool_call(
    ToolCall(
        tool_name="check_stock",
        arguments={"wine_id": 1}
    ),
    allowed_tools={"check_stock"},
    allow_write=False
)

print("PASS")


# ==========================================
# TEST 2: FORBIDDEN TOOL
# ==========================================

print("\nTEST 2 - Forbidden tool")

try:

    guardrails.validate_tool_call(
        ToolCall(
            tool_name="calculate_margin",
            arguments={"wine_id": 1}
        ),
        allowed_tools={"search_wines"},
        allow_write=False
    )

except GuardrailViolation as error:

    print("Expected error:", error)

else:

    raise AssertionError(
        "Forbidden tool should be rejected."
    )

print("PASS")


# ==========================================
# TEST 3: WRITE PROTECTION
# ==========================================

print("\nTEST 3 - Write protection")

try:

    guardrails.validate_tool_call(
        ToolCall(
            tool_name="create_purchase_order",
            arguments={}
        ),
        allowed_tools={"create_purchase_order"},
        allow_write=False
    )

except GuardrailViolation as error:

    print("Expected error:", error)

else:

    raise AssertionError(
        "Write operation should be rejected."
    )

print("PASS")


# ==========================================
# TEST 4: MARGIN OUTPUT GUARDRAIL
# ==========================================

print("\nTEST 4 - Margin output guardrail")

result = registry.execute(
    ToolCall(
        tool_name="calculate_margin",
        arguments={"wine_id": 1}
    ),
    allowed_tools={"calculate_margin"}
)

assert result.success

task = TaskState(
    session_id="test_session",
    request="Quelle marge sur le vin numero 1 ?",
    skill="inventory_management"
)

task.context.tool_results.append(result)

answer = guardrails.validate_final_response(
    task,
    "La marge brute est de 66,67 %."
)

print(answer)

assert "20.00 €" in answer
assert "66.67 %" in answer
assert "200.00 %" in answer

print("PASS")


# ==========================================
# TEST 5: LOW STOCK COMPLETENESS
# ==========================================

print("\nTEST 5 - Low stock completeness")

result = registry.execute(
    ToolCall(
        tool_name="get_low_stock_wines",
        arguments={
            "include_out_of_stock": True
        }
    ),
    allowed_tools={"get_low_stock_wines"}
)

assert result.success

task = TaskState(
    session_id="test_session",
    request="Quels vins sont en stock faible ?",
    skill="inventory_management"
)

task.context.tool_results.append(result)

answer = guardrails.validate_final_response(
    task,
    "Voici quelques vins en stock faible."
)

print(answer)

for wine in result.data["wines"]:

    assert wine["name"] in answer

print("PASS")


# ==========================================
# TEST 6: RESTOCK PLAN GUARDRAIL
# ==========================================

print("\nTEST 6 - Restock plan guardrail")

result = registry.execute(
    ToolCall(
        tool_name="prepare_restock_plan",
        arguments={}
    ),
    allowed_tools={"prepare_restock_plan"}
)

assert result.success

task = TaskState(
    session_id="test_session",
    request="Combien coute le reapprovisionnement ?",
    skill="supplier_order"
)

task.context.tool_results.append(result)

answer = guardrails.validate_final_response(
    task,
    "Toutes les commandes ont ete envoyees."
)

print(answer)

assert "Aucune commande n'a été créée" in answer

assert (
    f"{result.data['total_amount']:.2f}"
    in answer
)

print("PASS")


# ==========================================
# TEST 7: RETRY SUCCESS
# ==========================================

print("\nTEST 7 - Retry success")

attempts = []

retry_events = []


def unstable_operation():

    attempts.append(1)

    if len(attempts) < 3:

        raise httpx.ReadTimeout(
            "Simulated timeout"
        )

    return "Success"


handler = RetryHandler(
    max_retries=2,
    delay=0
)

result = handler.execute(
    unstable_operation,
    on_retry=lambda attempt, error:
        retry_events.append(attempt)
)

assert result == "Success"
assert len(attempts) == 3
assert len(retry_events) == 2

print("Attempts:", len(attempts))
print("Retries:", len(retry_events))

print("PASS")


# ==========================================
# TEST 8: RETRY LIMIT
# ==========================================

print("\nTEST 8 - Retry limit")

attempts = []


def failing_operation():

    attempts.append(1)

    raise httpx.ReadTimeout(
        "Permanent timeout"
    )


try:

    handler.execute(failing_operation)

except httpx.ReadTimeout:

    print("Expected timeout after retries.")

else:

    raise AssertionError(
        "Retry limit should be enforced."
    )

assert len(attempts) == 3

print("PASS")


# ==========================================
# TEST 9: NON-RETRYABLE ERROR
# ==========================================

print("\nTEST 9 - Non-retryable error")

attempts = []


def invalid_operation():

    attempts.append(1)

    raise ValueError(
        "Invalid parameters"
    )


try:

    handler.execute(invalid_operation)

except ValueError:

    print("Expected validation error.")

else:

    raise AssertionError(
        "Validation error should be raised."
    )

assert len(attempts) == 1

print("PASS")


# ==========================================
# TEST 10: TRACE LOGGER
# ==========================================

print("\nTEST 10 - Trace logger")

with tempfile.TemporaryDirectory() as temp_dir:

    path = Path(temp_dir) / "test_traces.jsonl"

    logger = TraceLogger(
        file_path=str(path),
        enabled=True
    )

    logger.log(
        "test_task",
        "tool_requested",
        tool_name="check_stock",
        arguments={"wine_id": 1}
    )

    logger.log(
        "test_task",
        "task_finished",
        status="completed"
    )

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        records = [
            json.loads(line)
            for line in file
        ]

    assert len(records) == 2

    assert records[0]["event"] == (
        "tool_requested"
    )

    assert records[1]["event"] == (
        "task_finished"
    )

    print(json.dumps(
        records,
        indent=4,
        ensure_ascii=False
    ))

print("PASS")


# ==========================================
# TEST 11: UNGROUNDED RESPONSE
# ==========================================

print("\nTEST 11 - Ungrounded response")

task = TaskState(
    session_id="test_session",
    request="Combien de bouteilles en stock ?",
    skill="inventory_management"
)

try:

    guardrails.validate_final_response(
        task,
        "Nous avons 25 bouteilles."
    )

except GuardrailViolation as error:

    print("Expected error:", error)

else:

    raise AssertionError(
        "Ungrounded response should be rejected."
    )

print("PASS")

print("\nAll reliability tests passed!")
