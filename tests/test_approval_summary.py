"""Unit tests with independent synthetic order snapshots."""
import unittest
from types import SimpleNamespace as NS
from harness.approval_summary import format_approval_summary


def result(oid=8, status="pending_approval", qty=7, unit=90.0):
    return NS(tool_name="create_purchase_order", success=True, data={
        "order_id": oid, "status": status, "supplier_id": 9,
        "supplier_name": "Test supplier", "total_amount": qty * unit,
        "items": [{"wine_id": 71, "name": "Test wine", "quantity": qty,
                   "unit_cost": unit, "line_total": qty * unit}]})


def summary(results, pending, threshold=500):
    return format_approval_summary(NS(context=NS(tool_results=results,
                                                pending_order_ids=pending)), threshold)


class ApprovalSummaryTests(unittest.TestCase):
    def test_single(self):
        text = summary([result()], [8])
        for value in ("Commande n° 8", "Test supplier", "Test wine", "vin n° 71",
                      "7 bouteille(s)", "90.00 €", "Montant total : 630.00 €",
                      "500.00 €", "Aucune commande n'a été envoyée"):
            self.assertIn(value, text)

    def test_multiple(self):
        text = summary([result(), result(9, qty=8)], [8, 9])
        self.assertIn("Commande n° 9", text)
        self.assertIn("Montant total : 720.00 €", text)
        self.assertEqual(text.count("en attente d'approbation"), 2)

    def test_mixed_draft(self):
        text = summary([result(3, "draft", 1), result()], [8])
        self.assertIn("Commande n° 3 — brouillon", text)
        self.assertEqual(text.count("en attente d'approbation"), 1)

    def test_multiple_items(self):
        r = result()
        r.data["items"].append(dict(wine_id=72, name="Second wine", quantity=2,
                                    unit_cost=10, line_total=20))
        r.data["total_amount"] = 650
        text = summary([r], [8])
        self.assertIn("Second wine", text)
        self.assertIn("Montant total : 650.00 €", text)

    def test_failed_call(self):
        failed = NS(tool_name="create_purchase_order", success=False, data=None)
        text = summary([result(), failed], [8])
        self.assertIn("1 tentative(s) de création ont échoué", text)
        self.assertEqual(text.count("Commande n°"), 1)

    def test_missing_evidence(self):
        text = summary([], [8])
        self.assertIn("Commande n° 8", text)
        self.assertIn("Détails vérifiés indisponibles", text)
        self.assertNotIn("Montant total", text)

    def test_incomplete_evidence(self):
        r = result()
        del r.data["items"]
        self.assertIn("Détails vérifiés indisponibles", summary([r], [8]))

    def test_duplicate_snapshot(self):
        text = summary([result(), result()], [8, 8])
        self.assertEqual(text.count("Commande n° 8"), 1)

    def test_configurable_threshold(self):
        self.assertIn("600.00 €", summary([result()], [8], 600))

    def test_unrelated_tool_ignored(self):
        other = NS(tool_name="prepare_restock_plan", success=True, data={"order_id": 99})
        self.assertNotIn("99", summary([result(), other], [8]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
