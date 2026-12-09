
import sqlite3

from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime, timezone

import data.database as database

from harness.approval import (
    ApprovalManager,
    ApprovalError
)


# ==========================================
# TEST HELPERS
# ==========================================

def create_test_order(
    amount,
    status="pending_approval",
    approval_required=True
):

    conn = database.get_connection()

    try:

        with conn:

            supplier = conn.execute("""
                SELECT supplier_id
                FROM suppliers
                ORDER BY supplier_id
                LIMIT 1
            """).fetchone()

            cursor = conn.execute("""
                INSERT INTO purchase_orders (
                    supplier_id,
                    created_at,
                    total_amount,
                    status,
                    approval_required
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                supplier["supplier_id"],
                datetime.now(timezone.utc).isoformat(),
                amount,
                status,
                int(approval_required)
            ))

            return cursor.lastrowid

    finally:
        conn.close()


def get_order(order_id):

    conn = database.get_connection()

    try:

        row = conn.execute("""
            SELECT *
            FROM purchase_orders
            WHERE order_id = ?
        """, (order_id,)).fetchone()

        return dict(row) if row else None

    finally:
        conn.close()


def get_stock_snapshot():

    conn = database.get_connection()

    try:

        rows = conn.execute("""
            SELECT wine_id, stock_quantity
            FROM wines
            ORDER BY wine_id
        """).fetchall()

        return [dict(row) for row in rows]

    finally:
        conn.close()


def expect_approval_error(operation):

    try:
        operation()

    except ApprovalError as error:
        print("Expected error:", error)

    else:
        raise AssertionError(
            "An ApprovalError was expected."
        )


# ==========================================
# APPROVAL TESTS
# ==========================================

def run_tests():

    manager = ApprovalManager()

    initial_stock = get_stock_snapshot()

    order_1 = create_test_order(750)
    order_2 = create_test_order(1200)
    order_3 = create_test_order(800)

    order_4 = create_test_order(
        amount=300,
        status="draft",
        approval_required=False
    )

    # ======================================
    # TEST 1 - Pending orders
    # ======================================

    print("\nTEST 1 - Get pending orders")

    pending = manager.get_pending_orders()

    pending_ids = {
        order["order_id"]
        for order in pending
    }

    assert order_1 in pending_ids
    assert order_2 in pending_ids
    assert order_3 in pending_ids
    assert order_4 not in pending_ids

    print("PASS")

    # ======================================
    # TEST 2 - Approve order
    # ======================================

    print("\nTEST 2 - Approve order")

    result = manager.approve_order(
        order_id=order_1,
        actor="manager_01",
        actor_role="manager",
        comment="Budget approved"
    )

    print(result)

    assert result["status"] == "approved"
    assert result["total_amount"] == 750
    assert get_order(order_1)["status"] == "approved"

    assert (
        get_order(order_1)["approved_by"]
        == "manager_01"
    )

    print("PASS")

    # ======================================
    # TEST 3 - Reject order
    # ======================================

    print("\nTEST 3 - Reject order")

    result = manager.reject_order(
        order_id=order_2,
        actor="manager_01",
        actor_role="manager",
        comment="Budget exceeded"
    )

    print(result)

    assert result["status"] == "rejected"
    assert get_order(order_2)["status"] == "rejected"
    assert get_order(order_2)["approved_by"] is None

    print("PASS")

    # ======================================
    # TEST 4 - Unauthorized user
    # ======================================

    print("\nTEST 4 - Unauthorized user")

    expect_approval_error(
        lambda: manager.approve_order(
            order_id=order_3,
            actor="employee_01",
            actor_role="employee"
        )
    )

    assert (
        get_order(order_3)["status"]
        == "pending_approval"
    )

    print("PASS")

    # ======================================
    # TEST 5 - Double approval
    # ======================================

    print("\nTEST 5 - Double approval")

    expect_approval_error(
        lambda: manager.approve_order(
            order_id=order_1,
            actor="manager_01",
            actor_role="manager"
        )
    )

    print("PASS")

    # ======================================
    # TEST 6 - Approve rejected order
    # ======================================

    print("\nTEST 6 - Approve rejected order")

    expect_approval_error(
        lambda: manager.approve_order(
            order_id=order_2,
            actor="manager_01",
            actor_role="manager"
        )
    )

    print("PASS")

    # ======================================
    # TEST 7 - Approve draft order
    # ======================================

    print("\nTEST 7 - Approve draft order")

    expect_approval_error(
        lambda: manager.approve_order(
            order_id=order_4,
            actor="manager_01",
            actor_role="manager"
        )
    )

    print("PASS")

    # ======================================
    # TEST 8 - Unknown order
    # ======================================

    print("\nTEST 8 - Unknown order")

    expect_approval_error(
        lambda: manager.approve_order(
            order_id=999999,
            actor="manager_01",
            actor_role="manager"
        )
    )

    print("PASS")

    # ======================================
    # TEST 9 - Missing manager identity
    # ======================================

    print("\nTEST 9 - Missing manager identity")

    expect_approval_error(
        lambda: manager.approve_order(
            order_id=order_3,
            actor="",
            actor_role="manager"
        )
    )

    print("PASS")

    # ======================================
    # TEST 10 - Approval audit history
    # ======================================

    print("\nTEST 10 - Approval audit history")

    history_1 = manager.get_approval_history(
        order_1
    )

    history_2 = manager.get_approval_history(
        order_2
    )

    print(history_1)
    print(history_2)

    assert len(history_1) == 1
    assert len(history_2) == 1

    assert history_1[0]["decision"] == "approved"
    assert history_1[0]["decided_by"] == "manager_01"

    assert history_2[0]["decision"] == "rejected"
    assert history_2[0]["comment"] == "Budget exceeded"

    assert manager.get_approval_history(order_3) == []

    print("PASS")

    # ======================================
    # TEST 11 - Pending list after decisions
    # ======================================

    print("\nTEST 11 - Updated pending orders")

    pending_ids = {
        order["order_id"]
        for order in manager.get_pending_orders()
    }

    assert order_1 not in pending_ids
    assert order_2 not in pending_ids
    assert order_3 in pending_ids

    print("PASS")

    # ======================================
    # TEST 12 - Stock integrity
    # ======================================

    print("\nTEST 12 - Stock integrity")

    final_stock = get_stock_snapshot()

    assert initial_stock == final_stock

    print("No stock quantity was modified.")
    print("PASS")

    print("\nAll approval tests passed!")


# ==========================================
# TEST DATABASE ISOLATION
# ==========================================

def main():

    original_db_path = database.DB_PATH

    with TemporaryDirectory() as temp_dir:

        test_db_path = (
            Path(temp_dir) / "restaurant_test.db"
        )

        source = sqlite3.connect(
            original_db_path
        )

        destination = sqlite3.connect(
            test_db_path
        )

        try:
            source.backup(destination)

        finally:
            destination.close()
            source.close()

        database.DB_PATH = test_db_path

        try:
            run_tests()

        finally:
            database.DB_PATH = original_db_path


if __name__ == "__main__":
    main()
