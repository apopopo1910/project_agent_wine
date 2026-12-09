
import sqlite3
import tempfile

from pathlib import Path
from contextlib import closing
from config import APPROVAL_THRESHOLD

import data.database as db

from tools.supplier_tools import (
    get_supplier_details,
    prepare_restock_plan,
    create_purchase_order,
    requires_approval,
    money
)

from models.schemas import (
    SupplierDetailsInput,
    RestockPlanInput,
    PurchaseOrderInput,
    OrderItemInput
)


original_db = db.DB_PATH


with tempfile.TemporaryDirectory() as temp_dir:

    test_db = Path(temp_dir) / "test_restaurant.db"

    # Create a temporary database copy
    with closing(sqlite3.connect(original_db)) as source:
        with closing(sqlite3.connect(test_db)) as target:
            source.backup(target)

    db.DB_PATH = test_db

    try:

        # Reset orders in the temporary copy only
        db.execute_query("DELETE FROM order_items")
        db.execute_query("DELETE FROM purchase_orders")

        # Retrieve a reference wine
        wine = db.fetch_one("""
            SELECT *
            FROM wines
            WHERE wine_id = 1
        """)

        supplier_id = wine["supplier_id"]
        initial_stock = wine["stock_quantity"]


        # ==========================================
        # TEST 1: SUPPLIER DETAILS
        # ==========================================

        print("\nTEST 1 - Supplier details")

        result = get_supplier_details(
            SupplierDetailsInput(
                supplier_id=supplier_id
            )
        )

        print(result.model_dump_json(indent=4))

        assert result.supplier_id == supplier_id


        # ==========================================
        # TEST 2: RESTOCK PLAN
        # ==========================================

        print("\nTEST 2 - Restock plan")

        plan = prepare_restock_plan(
            RestockPlanInput()
        )

        total_bottles = 0

        for order in plan.orders:

            print(
                f"\nSupplier: {order.supplier_name}"
            )

            for item in order.items:

                print(
                    f"  {item.name} | "
                    f"Quantity: {item.quantity} | "
                    f"Total: {item.line_total} EUR"
                )

                total_bottles += item.quantity

            print(f"Order total: {order.total_amount} EUR")
            print(f"Approval: {order.approval_required}")

        print(f"\nTotal bottles: {total_bottles}")
        print(f"Grand total: {plan.total_amount} EUR")

        assert plan.orders

        assert money(plan.total_amount) == sum(
            money(order.total_amount)
            for order in plan.orders
        )

        # Planning must not create orders
        assert db.fetch_one("""
            SELECT COUNT(*) AS total
            FROM purchase_orders
        """)["total"] == 0


        # ==========================================
        # TEST 3: SMALL PURCHASE ORDER
        # ==========================================

        print("\nTEST 3 - Small purchase order")

        request = PurchaseOrderInput(
            supplier_id=supplier_id,
            items=[
                OrderItemInput(
                    wine_id=1,
                    quantity=2
                )
            ]
        )

        result = create_purchase_order(request)

        print(result.model_dump_json(indent=4))

        assert result.status == "draft"
        assert result.approval_required is False
        assert result.total_amount == 20.0

        saved_order = db.fetch_one("""
            SELECT *
            FROM purchase_orders
            WHERE order_id = ?
        """, (result.order_id,))

        assert saved_order is not None


        # ==========================================
        # TEST 4: DUPLICATE ORDER
        # ==========================================

        print("\nTEST 4 - Duplicate order")

        try:
            create_purchase_order(request)

        except ValueError as error:
            print(f"Expected error: {error}")

        else:
            raise AssertionError(
                "Duplicate order should be rejected."
            )

        # Reset orders for the next test
        db.execute_query("DELETE FROM order_items")
        db.execute_query("DELETE FROM purchase_orders")


        # ==========================================
        # TEST 5: APPROVAL REQUIRED
        # ==========================================

        print("\nTEST 5 - Approval required")

        request = PurchaseOrderInput(
            supplier_id=supplier_id,
            items=[
                OrderItemInput(
                    wine_id=1,
                    quantity=60
                )
            ]
        )

        result = create_purchase_order(request)

        print(result.model_dump_json(indent=4))

        assert result.total_amount == 600.0
        assert result.status == "pending_approval"
        assert result.approval_required is True


        # ==========================================
        # TEST 6: INVALID SUPPLIER
        # ==========================================

        print("\nTEST 6 - Invalid supplier")

        try:

            create_purchase_order(
                PurchaseOrderInput(
                    supplier_id=9999,
                    items=[
                        OrderItemInput(
                            wine_id=1,
                            quantity=2
                        )
                    ]
                )
            )

        except LookupError as error:
            print(f"Expected error: {error}")

        else:
            raise AssertionError(
                "Invalid supplier should be rejected."
            )


        # ==========================================
        # TEST 7: APPROVAL BOUNDARY
        # ==========================================

        print("\nTEST 7 - Approval threshold")

        assert requires_approval(money(499)) is False
        assert requires_approval(money(500)) is False
        assert requires_approval(money(501)) is True

        print("Approval threshold validated.")


        # ==========================================
        # TEST 8: STOCK UNCHANGED
        # ==========================================

        print("\nTEST 8 - Stock unchanged")

        current_stock = db.fetch_one("""
            SELECT stock_quantity
            FROM wines
            WHERE wine_id = 1
        """)["stock_quantity"]

        assert current_stock == initial_stock

        print("Stock has not been modified.")


        # ==========================================
        # TEST 9: SUPPLIER MISMATCH
        # ==========================================

        print("\nTEST 9 - Supplier mismatch")

        other_wine = db.fetch_one("""
            SELECT wine_id
            FROM wines
            WHERE supplier_id != ?
            LIMIT 1
        """, (supplier_id,))

        before = db.fetch_one("""
            SELECT COUNT(*) AS total
            FROM purchase_orders
        """)["total"]

        try:
            create_purchase_order(
                PurchaseOrderInput(
                    supplier_id=supplier_id,
                    items=[
                        OrderItemInput(
                            wine_id=other_wine["wine_id"],
                            quantity=2
                        )
                    ]
                )
            )

        except ValueError as error:
            print(f"Expected error: {error}")

        else:
            raise AssertionError(
                "Supplier mismatch should be rejected."
            )

        after = db.fetch_one("""
            SELECT COUNT(*) AS total
            FROM purchase_orders
        """)["total"]

        assert before == after

        print("\nAll tests passed!")

    finally:

        # Restore the original database path
        db.DB_PATH = original_db


print("Temporary test database deleted.")
print("Original database unchanged.")
