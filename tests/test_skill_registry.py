"""Unit tests for skill registration and least-privilege tool exposure."""
import unittest

from harness.tool_registry import build_tool_registry
from harness.skill_registry import build_skill_registry, SkillDefinition
from models.schemas import ToolCall


WINE_TOOLS = {
    "search_wines", "get_wine_details", "get_dish_details",
    "check_stock", "resolve_wine_reference",
}


class SkillRegistryTests(unittest.TestCase):
    def setUp(self):
        self.tools = build_tool_registry()
        self.registry = build_skill_registry(self.tools)

    def spec_names(self, skill, **kwargs):
        specs = self.registry.get_skill_tools(skill, **kwargs)
        names = {spec["function"]["name"] for spec in specs}
        self.assertEqual(len(names), len(specs))
        return names

    def test_registered_skills(self):
        self.assertEqual(set(self.registry.list_skills()),
                         {"wine_pairing", "inventory_management", "supplier_order"})

    def test_get_skill(self):
        skill = self.registry.get_skill("wine_pairing")
        self.assertEqual(skill.name, "wine_pairing")
        self.assertEqual(set(skill.allowed_tools), WINE_TOOLS)
        self.assertIs(skill.allow_write, False)

    def test_skill_specifications(self):
        self.assertEqual(len(self.registry.get_skill_specs()), 3)

    def test_wine_pairing_tools(self):
        self.assertEqual(self.spec_names("wine_pairing"), WINE_TOOLS)

    def test_supplier_write_protection(self):
        names = self.spec_names("supplier_order")
        self.assertIn("prepare_restock_plan", names)
        self.assertNotIn("create_purchase_order", names)
        self.assertEqual(names, set(self.registry.get_skill("supplier_order").allowed_tools)
                         - {"create_purchase_order"})

    def test_authorized_write_access(self):
        names = self.spec_names("supplier_order", write_authorized=True)
        self.assertIn("create_purchase_order", names)
        self.assertEqual(names, self.spec_names("supplier_order") | {"create_purchase_order"})
        self.assertEqual(names, set(self.registry.get_skill("supplier_order").allowed_tools))

    def test_unknown_skill(self):
        with self.assertRaises(LookupError):
            self.registry.get_skill("unknown_skill")

    def test_unknown_tool_in_skill(self):
        invalid = SkillDefinition(
            name="invalid_skill",
            description="Test invalid skill",
            instructions="Test",
            allowed_tools=frozenset({"non_existent_tool"}),
            examples=(),
        )
        with self.assertRaises(ValueError):
            self.registry.register(invalid)

    def test_duplicate_skill(self):
        with self.assertRaises(ValueError):
            self.registry.register(self.registry.get_skill("wine_pairing"))

    def test_registry_integration(self):
        skill = self.registry.get_skill("inventory_management")
        self.assertNotIn("create_purchase_order", skill.allowed_tools)
        result = self.tools.execute(
            ToolCall(tool_name="check_stock", arguments={"wine_id": 1}),
            allowed_tools=set(skill.allowed_tools), allow_write=False,
        )
        self.assertTrue(result.success)
        self.assertEqual(result.data["wine_id"], 1)

    def test_forbidden_tool_execution(self):
        skill = self.registry.get_skill("wine_pairing")
        result = self.tools.execute(
            ToolCall(tool_name="calculate_margin", arguments={"wine_id": 1}),
            allowed_tools=set(skill.allowed_tools), allow_write=False,
        )
        self.assertFalse(result.success)
        self.assertEqual(result.error_type, "PermissionError")


if __name__ == "__main__":
    unittest.main()
