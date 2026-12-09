
from datetime import datetime, timezone
from decimal import Decimal
from contextlib import closing

from config import APPROVAL_THRESHOLD

from data.database import (
    fetch_one,
    fetch_all,
    get_connection
)

from tools.inventory_tools import get_low_stock_wines

from models.schemas import (
    SupplierDetailsInput,
    SupplierOutput,
    OrderItemOutput,
    LowStockInput,
    RestockPlanInput,
    RestockPlanOutput,
    SupplierOrderPlan,
    PurchaseOrderInput,
    PurchaseOrderOutput
)


# ==========================================
# HELPERS
# ==========================================

def money(value) -> Decimal:
    """Convert a monetary amount to a decimal."""

    return Decimal(str(value)).quantize(
        Decimal("0.01")
    )


def build_order_item(row, quantity):

    unit_cost = money(row["purchase_price"])
    line_total = unit_cost * quantity

    return OrderItemOutput(
        wine_id=row["wine_id"],
        name=row["name"],
        quantity=quantity,
        unit_cost=float(unit_cost),
        line_total=float(line_total)
    )


def calculate_order_total(items):

    return sum(
        (money(item.line_total) for item in items),
        Decimal("0.00")
    )


def requires_approval(total):

    return total > money(APPROVAL_THRESHOLD)


# ==========================================
# TOOL 1: GET SUPPLIER DETAILS
# ==========================================

def get_supplier_details(
    request: SupplierDetailsInput
) -> SupplierOutput:

    row = fetch_one("""
        SELECT *
        FROM suppliers
        WHERE supplier_id = ?
    """, (request.supplier_id,))

    if row is None:
        raise LookupError(
            f"Supplier {request.supplier_id} not found."
        )

    return SupplierOutput.model_validate(row)


# ==========================================
# TOOL 2: PREPARE RESTOCK PLAN
# ==========================================

def prepare_restock_plan(
    request: RestockPlanInput
) -> RestockPlanOutput:

    # Reuse the existing inventory tool
    low_stock = get_low_stock_wines(
        LowStockInput(
            include_out_of_stock=(
                request.include_out_of_stock
            )
        )
    )

    # Retrieve supplier and purchase price information
    rows = fetch_all("""
        SELECT w.wine_id, w.name,
               w.purchase_price,
               w.supplier_id,
               s.name AS supplier_name
        FROM wines w
        JOIN suppliers s
            ON w.supplier_id = s.supplier_id
    """)

    wine_details = {
        row["wine_id"]: row
        for row in rows
    }

    # Exclude wines already included in an open order
    open_items = fetch_all("""
        SELECT DISTINCT oi.wine_id
        FROM order_items oi
        JOIN purchase_orders po
            ON oi.order_id = po.order_id
        WHERE po.status IN (
            'draft', 'pending_approval', 'approved'
        )
    """)

    already_ordered = {
        row["wine_id"]
        for row in open_items
    }

    grouped_orders = {}

    for wine in low_stock.wines:

        quantity = wine.recommended_quantity

        if quantity <= 0:
            continue

        if wine.wine_id in already_ordered:
            continue

        row = wine_details[wine.wine_id]

        supplier_id = row["supplier_id"]

        if supplier_id not in grouped_orders:

            grouped_orders[supplier_id] = {
                "supplier_name": row["supplier_name"],
                "items": []
            }

        item = build_order_item(row, quantity)

        grouped_orders[supplier_id]["items"].append(
            item
        )

    orders = []

    for supplier_id, group in grouped_orders.items():

        items = group["items"]
        total = calculate_order_total(items)

        orders.append(
            SupplierOrderPlan(
                supplier_id=supplier_id,
                supplier_name=group["supplier_name"],
                items=items,
                total_amount=float(total),
                approval_required=requires_approval(
                    total
                )
            )
        )

    grand_total = sum(
        (money(order.total_amount) for order in orders),
        Decimal("0.00")
    )

    return RestockPlanOutput(
        orders=orders,
        total_amount=float(grand_total)
    )


# ==========================================
# TOOL 3: CREATE PURCHASE ORDER
# ==========================================

def create_purchase_order(
    request: PurchaseOrderInput
) -> PurchaseOrderOutput:

    wine_ids = [
        item.wine_id for item in request.items
    ]

    # Prevent duplicate wine references
    if len(wine_ids) != len(set(wine_ids)):

        raise ValueError(
            "Duplicate wines in the purchase order."
        )

    with closing(get_connection()) as conn:

        with conn:

            # Start a write transaction
            conn.execute("BEGIN IMMEDIATE")

            # Check supplier existence
            supplier = conn.execute("""
                SELECT *
                FROM suppliers
                WHERE supplier_id = ?
            """, (request.supplier_id,)).fetchone()

            if supplier is None:

                raise LookupError(
                    "Supplier not found."
                )

            items = []

            for requested_item in request.items:

                # Retrieve actual wine information
                wine = conn.execute("""
                    SELECT *
                    FROM wines
                    WHERE wine_id = ?
                """, (
                    requested_item.wine_id,
                )).fetchone()

                if wine is None:

                    raise LookupError(
                        f"Wine {requested_item.wine_id} "
                        "not found."
                    )

                # Check supplier compatibility
                if wine["supplier_id"] != request.supplier_id:

                    raise ValueError(
                        f"Wine {wine['wine_id']} "
                        "does not belong to this supplier."
                    )

                # Prevent duplicate pending orders
                existing = conn.execute("""
                    SELECT oi.order_item_id
                    FROM order_items oi
                    JOIN purchase_orders po
                        ON oi.order_id = po.order_id
                    WHERE oi.wine_id = ?
                    AND po.status IN (
                        'draft',
                        'pending_approval',
                        'approved'
                    )
                """, (wine["wine_id"],)).fetchone()

                if existing is not None:

                    raise ValueError(
                        f"Wine {wine['wine_id']} is "
                        "already included in an open order."
                    )

                items.append(
                    build_order_item(
                        wine,
                        requested_item.quantity
                    )
                )

            # Calculate total and approval status
            total = calculate_order_total(items)

            approval_required = requires_approval(
                total
            )

            status = (
                "pending_approval"
                if approval_required
                else "draft"
            )

            created_at = datetime.now(
                timezone.utc
            ).isoformat()

            # Insert purchase order
            cursor = conn.execute("""
                INSERT INTO purchase_orders (
                    supplier_id,
                    created_at,
                    total_amount,
                    status,
                    approval_required,
                    approved_by
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                request.supplier_id,
                created_at,
                float(total),
                status,
                int(approval_required),
                None
            ))

            order_id = cursor.lastrowid

            # Insert order items
            conn.executemany("""
                INSERT INTO order_items (
                    order_id,
                    wine_id,
                    quantity,
                    unit_cost
                )
                VALUES (?, ?, ?, ?)
            """, [
                (
                    order_id,
                    item.wine_id,
                    item.quantity,
                    item.unit_cost
                )
                for item in items
            ])

            # Validate output before committing
            result = PurchaseOrderOutput(
                order_id=order_id,
                supplier_id=request.supplier_id,
                supplier_name=supplier["name"],
                items=items,
                total_amount=float(total),
                approval_required=approval_required,
                status=status,
                created_at=created_at
            )

    return result
