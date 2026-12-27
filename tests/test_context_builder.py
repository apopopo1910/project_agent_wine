"""Context construction tests; live model test is explicitly opt-in."""
import os
import unittest

from harness.context_builder import ContextBuilder
from harness.skill_registry import build_skill_registry
from harness.skill_router import SkillRouter
from harness.tool_registry import build_tool_registry
from models.llm_provider import build_llm_provider
from models.schemas import ToolCall


WINE_TOOLS = {
    "search_wines", "get_wine_details", "get_dish_details",
    "check_stock", "resolve_wine_reference",
}


class ContextBuilderTests(unittest.TestCase):
    def setUp(self):
        self.tools = build_tool_registry()
        self.skills = build_skill_registry(self.tools)
        self.builder = ContextBuilder(self.skills)

    def assert_context_tools(self, context):
        names = {spec["function"]["name"] for spec in context.tools}
        self.assertEqual(names, set(context.allowed_tools))
        self.assertEqual(len(context.tools), len(names))
        return names

    def test_wine_pairing_context(self):
        context = self.builder.build(
            user_request="Quel vin avec un bar au beurre blanc ?",
            skill_name="wine_pairing",
        )
        self.assertEqual(context.skill_name, "wine_pairing")
        self.assertEqual(self.assert_context_tools(context), WINE_TOOLS)
        self.assertIs(context.allow_write, False)

    def test_inventory_context(self):
        context = self.builder.build(
            user_request="Quels vins sont en rupture ?",
            skill_name="inventory_management",
        )
        names = self.assert_context_tools(context)
        self.assertTrue({"check_stock", "calculate_margin",
                         "get_low_stock_wines", "get_maturity_alerts"} <= names)
        self.assertNotIn("create_purchase_order", names)
        self.assertIs(context.allow_write, False)
        expected = set(self.skills.get_skill("inventory_management").allowed_tools)
        self.assertEqual(names, expected)

    def test_supplier_write_protection(self):
        context = self.builder.build(
            user_request="Prepare un reapprovisionnement.",
            skill_name="supplier_order",
        )
        names = self.assert_context_tools(context)
        self.assertIs(context.allow_write, False)
        self.assertIn("prepare_restock_plan", names)
        self.assertNotIn("create_purchase_order", names)
        expected = set(self.skills.get_skill("supplier_order").allowed_tools)
        self.assertEqual(names, expected - {"create_purchase_order"})

    def test_authorized_write_access(self):
        context = self.builder.build(
            user_request="Cree une commande fournisseur.",
            skill_name="supplier_order",
            write_authorized=True,
        )
        names = self.assert_context_tools(context)
        self.assertIs(context.allow_write, True)
        self.assertIn("create_purchase_order", names)
        self.assertEqual(names, set(self.skills.get_skill("supplier_order").allowed_tools))

    def test_history(self):
        context = self.builder.build(
            user_request="Un bar au beurre blanc.",
            skill_name="wine_pairing",
            history=[
                {"role": "user", "content": "Quel vin avec du poisson ?"},
                {"role": "assistant", "content": "Quel poisson souhaitez-vous servir ?"},
            ],
        )
        self.assertEqual(len(context.messages), 4)
        self.assertEqual(context.messages[0]["role"], "system")
        self.assertEqual(context.messages[-1]["content"], "Un bar au beurre blanc.")

    def test_read_only_stock_tool(self):
        context = self.builder.build(
            user_request="Combien de bouteilles du vin 1 ?",
            skill_name="inventory_management",
        )
        result = self.tools.execute(
            ToolCall(tool_name="check_stock", arguments={"wine_id": 1}),
            allowed_tools=context.allowed_tools,
            allow_write=context.allow_write,
        )
        self.assertTrue(result.success)
        self.assertEqual(result.data["wine_id"], 1)
        self.assertEqual(result.data["stock_quantity"], 9)

    @unittest.skipUnless(
        os.environ.get("RUN_LLM_INTEGRATION_TESTS") == "1",
        "Set RUN_LLM_INTEGRATION_TESTS=1 to exercise the configured real LLM",
    )
    def test_real_llm_tool_calling(self):
        # Optional integration test, uses the configured provider rather than
        # requiring a separately running Ollama service.
        provider = build_llm_provider()
        router = SkillRouter(provider, self.skills)
        request = "Combien de bouteilles du vin numero 1 avons-nous en stock ?"
        routing = router.route(request)
        self.assertEqual(routing.status, "selected")
        self.assertEqual(routing.skill, "inventory_management")
        context = self.builder.build(user_request=request, skill_name=routing.skill)
        self.assertIs(context.allow_write, False)
        response = provider.chat_with_tools(messages=context.messages, tools=context.tools)
        self.assertTrue(response.tool_calls, "The LLM did not request any tool.")
        stock_result = None
        for tool_call in response.tool_calls:
            name = tool_call.function.name
            result = self.tools.execute(
                ToolCall(tool_name=name, arguments=dict(tool_call.function.arguments)),
                allowed_tools=context.allowed_tools,
                allow_write=False,
            )
            self.assertTrue(result.success, result.error_message)
            if name in {"check_stock", "get_wine_details"}:
                self.assertEqual(result.data["wine_id"], 1)
                stock_result = result.data
        self.assertIsNotNone(stock_result, "No requested wine stock was retrieved.")
        self.assertEqual(stock_result["stock_quantity"], 9)


if __name__ == "__main__":
    unittest.main()
