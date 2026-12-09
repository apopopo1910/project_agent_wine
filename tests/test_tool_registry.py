
import json

from pydantic import Field

from harness.tool_registry import (
    build_tool_registry,
    ToolDefinition
)

from models.schemas import (
    ToolCall,
    ToolSchema,
    StockCheckInput
)


registry = build_tool_registry()

allowed_tools = set(registry.list_tools())


# ==========================================
# TEST 1: REGISTERED TOOLS
# ==========================================

print("\nTEST 1 - Registered tools")

tools = registry.list_tools()

for name in tools:
    print(f" - {name}")

assert len(tools) == 10


# ==========================================
# TEST 2: VALID TOOL EXECUTION
# ==========================================

print("\nTEST 2 - Valid tool execution")

result = registry.execute(
    ToolCall(
        tool_name="check_stock",
        arguments={"wine_id": 1}
    ),
    allowed_tools=allowed_tools
)

print(result.model_dump_json(indent=4))

assert result.success is True
assert result.data["wine_id"] == 1
assert result.data["stock_quantity"] == 9


# ==========================================
# TEST 3: INVALID PARAMETERS
# ==========================================

print("\nTEST 3 - Invalid parameters")

result = registry.execute(
    ToolCall(
        tool_name="search_wines",
        arguments={
            "color": "blue",
            "max_price": -40
        }
    ),
    allowed_tools=allowed_tools
)

print(result.model_dump_json(indent=4))

assert result.success is False
assert result.error_type == "input_validation"


# ==========================================
# TEST 4: UNKNOWN TOOL
# ==========================================

print("\nTEST 4 - Unknown tool")

result = registry.execute(
    ToolCall(
        tool_name="delete_database",
        arguments={}
    ),
    allowed_tools=allowed_tools
)

print(result.model_dump_json(indent=4))

assert result.success is False
assert result.error_type == "LookupError"


# ==========================================
# TEST 5: TOOL EXECUTION ERROR
# ==========================================

print("\nTEST 5 - Tool execution error")

result = registry.execute(
    ToolCall(
        tool_name="check_stock",
        arguments={"wine_id": 9999}
    ),
    allowed_tools=allowed_tools
)

print(result.model_dump_json(indent=4))

assert result.success is False
assert result.error_type == "LookupError"


# ==========================================
# TEST 6: SKILL PERMISSIONS
# ==========================================

print("\nTEST 6 - Skill permissions")

wine_pairing_tools = {
    "search_wines",
    "get_wine_details",
    "get_dish_details",
    "check_stock"
}

result = registry.execute(
    ToolCall(
        tool_name="calculate_margin",
        arguments={"wine_id": 1}
    ),
    allowed_tools=wine_pairing_tools
)

print(result.model_dump_json(indent=4))

assert result.success is False
assert result.error_type == "PermissionError"


# ==========================================
# TEST 7: WRITE PROTECTION
# ==========================================

print("\nTEST 7 - Write protection")

result = registry.execute(
    ToolCall(
        tool_name="create_purchase_order",
        arguments={
            "supplier_id": 1,
            "items": [
                {
                    "wine_id": 1,
                    "quantity": 10
                }
            ]
        }
    ),
    allowed_tools=allowed_tools,
    allow_write=False
)

print(result.model_dump_json(indent=4))

assert result.success is False
assert result.error_type == "PermissionError"


# ==========================================
# TEST 8: GENERATE LLM TOOL SPECIFICATIONS
# ==========================================

print("\nTEST 8 - LLM tool specifications")

specs = registry.get_tool_specs(
    allowed_tools={"search_wines"}
)

print(json.dumps(
    specs,
    indent=4,
    ensure_ascii=False
))

assert len(specs) == 1

assert specs[0]["function"]["name"] == "search_wines"

assert "parameters" in specs[0]["function"]


# ==========================================
# TEST 9: OUTPUT VALIDATION
# ==========================================

print("\nTEST 9 - Invalid tool output")


class FakeOutput(ToolSchema):
    stock_quantity: int = Field(ge=0)


def fake_tool(request):
    return {"stock_quantity": -5}


registry.register(
    ToolDefinition(
        name="fake_tool",
        description="Simulate an invalid tool result.",
        function=fake_tool,
        input_schema=StockCheckInput,
        output_schema=FakeOutput
    )
)

result = registry.execute(
    ToolCall(
        tool_name="fake_tool",
        arguments={"wine_id": 1}
    ),
    allowed_tools={"fake_tool"}
)

print(result.model_dump_json(indent=4))

assert result.success is False
assert result.error_type == "output_validation"


# ==========================================
# TEST 10: DUPLICATE REGISTRATION
# ==========================================

print("\nTEST 10 - Duplicate registration")

try:

    registry.register(
        registry.get_tool("search_wines")
    )

except ValueError as error:

    print(f"Expected error: {error}")

else:

    raise AssertionError(
        "Duplicate registration should be rejected."
    )


print("\nAll tests passed!")
