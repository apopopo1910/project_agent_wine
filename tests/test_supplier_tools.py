"""Supplier tests using a new seeded SQLite database for every test.

The demonstration database is never copied, reset or written by this suite.
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import data.database as db
from data import seed_database
from config import APPROVAL_THRESHOLD
from models.schemas import (
    SupplierDetailsInput, RestockPlanInput, PurchaseOrderInput, OrderItemInput,
)
from tools.supplier_tools import (
    get_supplier_details, prepare_restock_plan, create_purchase_order,
    requires_approval, money,
)


class SupplierToolsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.test_db = Path(temp.name) / "test_restaurant.db"
        # Both modules have a DB_PATH constant. Patch both, before seeding.
        # addCleanup restores the originals even if a test or setUp fails.
        db_path_patch = patch.object(db, "DB_PATH", self.test_db)
        db_path_patch.start()
        self.addCleanup(db_path_patch.stop)
        with patch.object(seed_database, "DB_PATH", self.test_db):
            seed_database.main()

        self.assertTrue(self.test_db.is_file())
        self.assertEqual(db.DB_PATH, self.test_db)
        wine = db.fetch_one("SELECT * FROM wines WHERE wine_id = 1")
        self.assertIsNotNone(wine)
        self.supplier_id = wine["supplier_id"]
        self.initial_stock = wine["stock_quantity"]
        self.assertEqual(self.order_count(), 0, "Seed CSV should contain no orders")

    def order_count(self):
        return db.fetch_one("SELECT COUNT(*) AS total FROM purchase_orders")["total"]

    def order_request(self, quantity, wine_id=1, supplier_id=None):
        return PurchaseOrderInput(
            supplier_id=self.supplier_id if supplier_id is None else supplier_id,
            items=[OrderItemInput(wine_id=wine_id, quantity=quantity)],
        )

    def assert_stock_unchanged(self):
        actual = db.fetch_one("SELECT stock_quantity FROM wines WHERE wine_id = 1")
        self.assertEqual(actual["stock_quantity"], self.initial_stock)

    def test_supplier_details(self):
        result = get_supplier_details(SupplierDetailsInput(supplier_id=self.supplier_id))
        self.assertEqual(result.supplier_id, self.supplier_id)

    def test_restock_plan(self):
        plan = prepare_restock_plan(RestockPlanInput())
        self.assertTrue(plan.orders)
        self.assertEqual(money(plan.total_amount),
                         sum(money(order.total_amount) for order in plan.orders))
        self.assertEqual(self.order_count(), 0, "Planning must not create orders")
        self.assert_stock_unchanged()

    def test_small_purchase_order(self):
        result = create_purchase_order(self.order_request(2))
        self.assertEqual(result.status, "draft")
        self.assertIs(result.approval_required, False)
        self.assertEqual(result.total_amount, 20.0)
        self.assertIsNotNone(db.fetch_one(
            "SELECT * FROM purchase_orders WHERE order_id = ?", (result.order_id,),
        ))
        self.assertEqual(self.order_count(), 1)
        self.assert_stock_unchanged()

    def test_duplicate_order(self):
        request = self.order_request(2)
        create_purchase_order(request)
        with self.assertRaises(ValueError):
            create_purchase_order(request)
        self.assertEqual(self.order_count(), 1)

    def test_approval_required(self):
        result = create_purchase_order(self.order_request(60))
        self.assertEqual(result.total_amount, 600.0)
        self.assertEqual(result.status, "pending_approval")
        self.assertIs(result.approval_required, True)
        self.assertEqual(self.order_count(), 1)
        self.assert_stock_unchanged()

    def test_invalid_supplier(self):
        with self.assertRaises(LookupError):
            create_purchase_order(self.order_request(2, supplier_id=9999))
        self.assertEqual(self.order_count(), 0)

    def test_approval_boundary(self):
        threshold = money(APPROVAL_THRESHOLD)
        self.assertFalse(requires_approval(threshold - money(1)))
        self.assertFalse(requires_approval(threshold))
        self.assertTrue(requires_approval(threshold + money(1)))

    def test_stock_unchanged(self):
        create_purchase_order(self.order_request(2))
        self.assert_stock_unchanged()

    def test_supplier_mismatch(self):
        other = db.fetch_one(
            "SELECT wine_id FROM wines WHERE supplier_id != ? LIMIT 1",
            (self.supplier_id,),
        )
        self.assertIsNotNone(other)
        with self.assertRaises(ValueError):
            create_purchase_order(self.order_request(2, wine_id=other["wine_id"]))
        self.assertEqual(self.order_count(), 0)
        self.assert_stock_unchanged()


if __name__ == "__main__":
    unittest.main()
