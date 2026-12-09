
from harness.tool_registry import build_tool_registry
from harness.skill_registry import build_skill_registry
from harness.context_builder import ContextBuilder
from harness.skill_router import SkillRouter

from models.llm_provider import OllamaProvider
from models.schemas import ToolCall


# ==========================================
# INITIALIZATION
# ==========================================

tool_registry = build_tool_registry()

skill_registry = build_skill_registry(
    tool_registry
)

builder = ContextBuilder(
    skill_registry
)

provider = OllamaProvider()

router = SkillRouter(
    provider,
    skill_registry
)


# ==========================================
# TEST 1: WINE PAIRING CONTEXT
# ==========================================

print("\nTEST 1 - Wine pairing context")

context = builder.build(
    user_request="Quel vin avec un bar au beurre blanc ?",
    skill_name="wine_pairing"
)

print("Skill:", context.skill_name)
print("Allowed tools:", sorted(context.allowed_tools))
print("Write access:", context.allow_write)

assert context.skill_name == "wine_pairing"
assert len(context.tools) == 4
assert context.allow_write is False
assert "search_wines" in context.allowed_tools
assert "create_purchase_order" not in context.allowed_tools

print("PASS")


# ==========================================
# TEST 2: INVENTORY CONTEXT
# ==========================================

print("\nTEST 2 - Inventory context")

context = builder.build(
    user_request="Quels vins sont en rupture ?",
    skill_name="inventory_management"
)

print("Allowed tools:", sorted(context.allowed_tools))

assert len(context.tools) == 6
assert "check_stock" in context.allowed_tools
assert "calculate_margin" in context.allowed_tools
assert "create_purchase_order" not in context.allowed_tools

print("PASS")


# ==========================================
# TEST 3: SUPPLIER WRITE PROTECTION
# ==========================================

print("\nTEST 3 - Supplier write protection")

context = builder.build(
    user_request="Prepare un reapprovisionnement.",
    skill_name="supplier_order"
)

assert context.allow_write is False
assert len(context.tools) == 5
assert "create_purchase_order" not in context.allowed_tools

print("PASS")


# ==========================================
# TEST 4: AUTHORIZED WRITE ACCESS
# ==========================================

print("\nTEST 4 - Authorized write access")

context = builder.build(
    user_request="Cree une commande fournisseur.",
    skill_name="supplier_order",
    write_authorized=True
)

assert context.allow_write is True
assert len(context.tools) == 6
assert "create_purchase_order" in context.allowed_tools

print("PASS")


# ==========================================
# TEST 5: HISTORY
# ==========================================

print("\nTEST 5 - Conversation history")

context = builder.build(
    user_request="Un bar au beurre blanc.",
    skill_name="wine_pairing",
    history=[
        {
            "role": "user",
            "content": "Quel vin avec du poisson ?"
        },
        {
            "role": "assistant",
            "content": "Quel poisson souhaitez-vous servir ?"
        }
    ]
)

assert len(context.messages) == 4
assert context.messages[0]["role"] == "system"
assert context.messages[-1]["content"] == "Un bar au beurre blanc."

print("PASS")


# ==========================================
# TEST 6: REAL LLM TOOL CALLING
# ==========================================

print("\nTEST 6 - Real LLM tool calling")

user_request = (
    "Combien de bouteilles du vin numero 1 "
    "avons-nous en stock ?"
)

# Step 1: Select skill
routing = router.route(user_request)

print("Selected skill:", routing.skill)

assert routing.status == "selected"
assert routing.skill == "inventory_management"

# Step 2: Build context
context = builder.build(
    user_request=user_request,
    skill_name=routing.skill
)

# Step 3: Send context to Ollama
response = provider.chat_with_tools(
    messages=context.messages,
    tools=context.tools
)

print("\nLLM content:")
print(response.content)

print("\nLLM tool calls:")
print(response.tool_calls)

assert response.tool_calls, (
    "The LLM did not request any tool."
)

# Step 4: Execute requested tools
stock_result = None

for tool_call in response.tool_calls:

    tool_name = tool_call.function.name
    arguments = dict(tool_call.function.arguments)

    print("\nRequested tool:", tool_name)
    print("Arguments:", arguments)

    call = ToolCall(
        tool_name=tool_name,
        arguments=arguments
    )

    result = tool_registry.execute(
        call,
        allowed_tools=context.allowed_tools,
        allow_write=context.allow_write
    )

    print(result.model_dump_json(indent=4))

    assert result.success is True

    if tool_name in {
        "check_stock",
        "get_wine_details"
    }:
        assert result.data["wine_id"] == 1
        stock_result = result.data

assert stock_result is not None, (
    "The LLM did not retrieve the requested wine stock."
)

assert stock_result["stock_quantity"] == 9

print("\nPASS")

print("\nAll tests passed!")
