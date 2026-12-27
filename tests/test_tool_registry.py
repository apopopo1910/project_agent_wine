"""Unit tests for the current eleven business tools and permission checks."""
import unittest

from pydantic import Field

from harness.tool_registry import build_tool_registry, ToolDefinition
from models.schemas import ToolCall, ToolSchema, StockCheckInput


EXPECTED_TOOLS = {
    "search_wines", "get_wine_details", "get_dish_details", "check_stock",
    "get_low_stock_wines", "get_maturity_alerts", "calculate_margin",
    "get_supplier_details", "prepare_restock_plan", "create_purchase_order",
    "resolve_wine_reference",
}
WINE_TOOLS = {
    "search_wines", "get_wine_details", "get_dish_details", "check_stock",
    "resolve_wine_reference",
}


class ToolRegistryTests(unittest.TestCase):
    def setUp(self):
        self.registry = build_tool_registry()
        self.allowed = set(self.registry.list_tools())

    def execute(self, name, arguments, allowed_tools=None, allow_write=False):
        return self.registry.execute(
            ToolCall(tool_name=name, arguments=arguments),
            allowed_tools=self.allowed if allowed_tools is None else allowed_tools,
            allow_write=allow_write,
        )

    def test_registered_tools(self):
        self.assertEqual(self.allowed, EXPECTED_TOOLS)
        self.assertEqual(len(self.registry.list_tools()), len(EXPECTED_TOOLS))

    def test_valid_execution(self):
        result = self.execute("check_stock", {"wine_id": 1})
        self.assertTrue(result.success)
        self.assertEqual(result.data["wine_id"], 1)
        self.assertEqual(result.data["stock_quantity"], 9)

    def test_invalid_parameters(self):
        result = self.execute("search_wines", {"color": "blue", "max_price": -40})
        self.assertFalse(result.success)
        self.assertEqual(result.error_type, "input_validation")

    def test_unknown_tool(self):
        result = self.execute("delete_database", {})
        self.assertFalse(result.success)
        self.assertEqual(result.error_type, "LookupError")

    def test_tool_execution_error(self):
        result = self.execute("check_stock", {"wine_id": 9999})
        self.assertFalse(result.success)
        self.assertEqual(result.error_type, "LookupError")

    def test_skill_permissions(self):
        result = self.execute("calculate_margin", {"wine_id": 1}, WINE_TOOLS)
        self.assertFalse(result.success)
        self.assertEqual(result.error_type, "PermissionError")

    def test_write_protection(self):
        result = self.execute("create_purchase_order", {
            "supplier_id": 1, "items": [{"wine_id": 1, "quantity": 10}],
        })
        self.assertFalse(result.success)
        self.assertEqual(result.error_type, "PermissionError")

    def test_generate_llm_tool_specifications(self):
        specs = self.registry.get_tool_specs(allowed_tools={"search_wines"})
        self.assertEqual(len(specs), 1)
        self.assertEqual(specs[0]["function"]["name"], "search_wines")
        self.assertIn("parameters", specs[0]["function"])

    def test_output_validation(self):
        class FakeOutput(ToolSchema):
            stock_quantity: int = Field(ge=0)

        def fake_tool(request):
            return {"stock_quantity": -5}

        self.registry.register(ToolDefinition(
            name="fake_tool", description="Simulate an invalid tool result.",
            function=fake_tool, input_schema=StockCheckInput, output_schema=FakeOutput,
        ))
        result = self.execute("fake_tool", {"wine_id": 1}, {"fake_tool"})
        self.assertFalse(result.success)
        self.assertEqual(result.error_type, "output_validation")

    def test_duplicate_registration(self):
        with self.assertRaises(ValueError):
            self.registry.register(self.registry.get_tool("search_wines"))


if __name__ == "__main__":
    unittest.main()
