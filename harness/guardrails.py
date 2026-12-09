from models.schemas import ToolCall, TaskState
from harness.stock_report import StockReportSelection, select_stock_rows


class GuardrailViolation(Exception):
    pass


class Guardrails:

    def validate_tool_call(self, call: ToolCall, allowed_tools: set[str],
                           allow_write: bool) -> None:
        if call.tool_name not in allowed_tools:
            raise GuardrailViolation(f"Tool not allowed: {call.tool_name}")
        if call.tool_name == "create_purchase_order" and not allow_write:
            raise GuardrailViolation("Write operations are not authorized.")

    def stock_report_result(self, task: TaskState):
        """Use structured selection only for the existing simple report path."""
        results = task.context.tool_results
        if task.skill == "inventory_management" and len(results) == 1:
            result = results[0]
            if (result.tool_name == "get_low_stock_wines" and result.success
                    and result.data is not None):
                return result
        return None

    def validate_final_response(self, task: TaskState, response: str, *,
                                stock_selection: StockReportSelection | None = None) -> str:
        if not response.strip():
            raise GuardrailViolation("Empty final response.")
        successful_results = [result for result in task.context.tool_results
                              if result.success and result.data is not None]
        if not successful_results:
            raise GuardrailViolation("No successful tool result.")

        stock_result = self.stock_report_result(task)
        if stock_selection is not None and stock_result is None:
            raise GuardrailViolation("Stock selection has no matching tool evidence.")
        if stock_result is not None:
            # Keep the original API for direct legacy callers that request the
            # full result set. AgentWorkflow always supplies a validated selection.
            if stock_selection is None:
                return self.format_low_stock(stock_result.data)
            try:
                data = select_stock_rows(stock_result.data, stock_selection)
            except (ValueError, KeyError, TypeError) as error:
                raise GuardrailViolation(f"Invalid stock selection: {error}") from error
            return self.format_low_stock(data, selected=True)

        if len(task.context.tool_results) == 1:
            result = successful_results[0]
            if task.skill == "inventory_management" and result.tool_name == "calculate_margin":
                return self.format_margin(result.data)
            if task.skill == "supplier_order" and result.tool_name == "prepare_restock_plan":
                return self.format_restock_plan(result.data)
        return response.strip()

    def format_margin(self, data: dict) -> str:
        return (
            f"Analyse de la marge pour {data['name']} :\n\n"
            f"- Prix d'achat : {data['purchase_price']:.2f} €\n"
            f"- Prix de vente : {data['selling_price']:.2f} €\n"
            f"- Marge brute par bouteille : {data['gross_profit']:.2f} €\n"
            f"- Taux de marque : {data['margin_percentage']:.2f} %\n"
            f"- Taux de marge : {data['markup_percentage']:.2f} %\n"
            f"- Marge potentielle du stock : {data['potential_stock_profit']:.2f} €"
        )

    def format_low_stock(self, data: dict, *, selected: bool = False) -> str:
        wines = data["wines"]
        if not wines:
            return ("Aucune référence parmi les résultats de l'outil ne correspond "
                    "aux critères de stock recherchés." if selected else
                    "Aucune référence ne correspond aux critères de stock recherchés.")
        prefix = "La sélection contient" if selected else "La recherche a retourné"
        lines = [f"{prefix} {len(wines)} références :\n"]
        for wine in wines:
            status = "Rupture de stock" if wine["stock_quantity"] == 0 else "Stock faible"
            lines.append(
                f"- {wine['name']} : {wine['stock_quantity']} bouteille(s), "
                f"seuil minimum {wine['min_stock']}, {status}. "
                f"Quantité recommandée : {wine['recommended_quantity']}."
            )
        out_of_stock = sum(wine["stock_quantity"] == 0 for wine in wines)
        lines.append(f"\nDans les résultats : {out_of_stock} référence(s) en rupture.")
        return "\n".join(lines)

    def format_restock_plan(self, data: dict) -> str:
        lines = [f"Coût prévisionnel du réapprovisionnement : {data['total_amount']:.2f} €.\n"]
        for order in data["orders"]:
            approval = ("validation du gérant nécessaire" if order["approval_required"]
                        else "sous le seuil de validation")
            lines.append(f"- {order['supplier_name']} : {order['total_amount']:.2f} € ({approval}).")
        lines.append("\nIl s'agit uniquement d'un plan prévisionnel. Aucune commande n'a été créée par cette tâche.")
        return "\n".join(lines)
