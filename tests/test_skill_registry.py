
import json

from harness.tool_registry import build_tool_registry

from harness.skill_registry import (
    build_skill_registry,
    SkillDefinition
)

from models.schemas import ToolCall


tool_registry = build_tool_registry()

skill_registry = build_skill_registry(
    tool_registry
)


# ==========================================
# TEST 1: REGISTERED SKILLS
# ==========================================

print("\nTEST 1 - Registered skills")

skills = skill_registry.list_skills()

for name in skills:
    print(f" - {name}")

assert len(skills) == 3


# ==========================================
# TEST 2: GET SKILL
# ==========================================

print("\nTEST 2 - Get wine pairing skill")

skill = skill_registry.get_skill("wine_pairing")

print(f"Name: {skill.name}")
print(f"Description: {skill.description}")
print(f"Allowed tools: {sorted(skill.allowed_tools)}")
print(f"Write access: {skill.allow_write}")

assert skill.name == "wine_pairing"
assert len(skill.allowed_tools) == 4
assert skill.allow_write is False


# ==========================================
# TEST 3: SKILL SPECIFICATIONS
# ==========================================

print("\nTEST 3 - Skill specifications")

specs = skill_registry.get_skill_specs()

print(json.dumps(
    specs,
    indent=4,
    ensure_ascii=False
))

assert len(specs) == 3


# ==========================================
# TEST 4: SKILL TOOL FILTERING
# ==========================================

print("\nTEST 4 - Wine pairing tools")

specs = skill_registry.get_skill_tools(
    "wine_pairing"
)

names = {
    spec["function"]["name"]
    for spec in specs
}

print(sorted(names))

assert len(names) == 4
assert "search_wines" in names
assert "calculate_margin" not in names
assert "create_purchase_order" not in names


# ==========================================
# TEST 5: WRITE PROTECTION
# ==========================================

print("\nTEST 5 - Supplier write protection")

specs = skill_registry.get_skill_tools(
    "supplier_order"
)

names = {
    spec["function"]["name"]
    for spec in specs
}

print(sorted(names))

assert len(names) == 5
assert "create_purchase_order" not in names


# ==========================================
# TEST 6: AUTHORIZED WRITE ACCESS
# ==========================================

print("\nTEST 6 - Authorized write access")

specs = skill_registry.get_skill_tools(
    "supplier_order",
    write_authorized=True
)

names = {
    spec["function"]["name"]
    for spec in specs
}

print(sorted(names))

assert len(names) == 6
assert "create_purchase_order" in names


# ==========================================
# TEST 7: UNKNOWN SKILL
# ==========================================

print("\nTEST 7 - Unknown skill")

try:
    skill_registry.get_skill("unknown_skill")

except LookupError as error:
    print(f"Expected error: {error}")

else:
    raise AssertionError(
        "Unknown skill should be rejected."
    )


# ==========================================
# TEST 8: UNKNOWN TOOL IN SKILL
# ==========================================

print("\nTEST 8 - Invalid skill definition")

invalid_skill = SkillDefinition(
    name="invalid_skill",
    description="Test invalid skill",
    instructions="Test",
    allowed_tools=frozenset({
        "non_existent_tool"
    }),
    examples=()
)

try:
    skill_registry.register(invalid_skill)

except ValueError as error:
    print(f"Expected error: {error}")

else:
    raise AssertionError(
        "Unknown tool should be rejected."
    )


# ==========================================
# TEST 9: DUPLICATE SKILL
# ==========================================

print("\nTEST 9 - Duplicate skill")

try:
    skill_registry.register(
        skill_registry.get_skill("wine_pairing")
    )

except ValueError as error:
    print(f"Expected error: {error}")

else:
    raise AssertionError(
        "Duplicate skill should be rejected."
    )


# ==========================================
# TEST 10: SKILL AND TOOL REGISTRY
# ==========================================

print("\nTEST 10 - Registry integration")

skill = skill_registry.get_skill(
    "inventory_management"
)

result = tool_registry.execute(

    ToolCall(
        tool_name="check_stock",
        arguments={"wine_id": 1}
    ),

    allowed_tools=set(skill.allowed_tools),

    allow_write=False
)

print(result.model_dump_json(indent=4))

assert result.success is True
assert result.data["wine_id"] == 1


# ==========================================
# TEST 11: FORBIDDEN TOOL EXECUTION
# ==========================================

print("\nTEST 11 - Forbidden tool execution")

skill = skill_registry.get_skill("wine_pairing")

result = tool_registry.execute(

    ToolCall(
        tool_name="calculate_margin",
        arguments={"wine_id": 1}
    ),

    allowed_tools=set(skill.allowed_tools),

    allow_write=False
)

print(result.model_dump_json(indent=4))

assert result.success is False
assert result.error_type == "PermissionError"


print("\nAll tests passed!")
