
from datetime import datetime, timezone

from data.database import get_connection


# ==========================================
# APPROVAL EXCEPTIONS
# ==========================================

class ApprovalError(Exception):
    pass


# ==========================================
# APPROVAL MANAGER
# ==========================================

class ApprovalManager:

    def __init__(self):
        self.initialize_database()

    # ======================================
    # DATABASE INITIALIZATION
    # ======================================

    def initialize_database(self):

        conn = get_connection()

        try:
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS approval_decisions (
                        decision_id INTEGER PRIMARY KEY,
                        order_id INTEGER NOT NULL UNIQUE,
                        decision TEXT NOT NULL
                            CHECK (
                                decision IN ('approved', 'rejected')
                            ),
                        decided_by TEXT NOT NULL,
                        decided_at TEXT NOT NULL,
                        comment TEXT,
                        FOREIGN KEY (order_id)
                            REFERENCES purchase_orders(order_id)
                    )
                """)

        finally:
            conn.close()

    # ======================================
    # GET PENDING ORDERS
    # ======================================

    def get_pending_orders(self) -> list[dict]:

        conn = get_connection()

        try:
            rows = conn.execute("""
                SELECT
                    po.order_id,
                    po.supplier_id,
                    s.name AS supplier_name,
                    po.created_at,
                    po.total_amount,
                    po.status,
                    po.approval_required

                FROM purchase_orders po

                JOIN suppliers s
                    ON po.supplier_id = s.supplier_id

                WHERE po.status = 'pending_approval'
                  AND po.approval_required = 1

                ORDER BY po.created_at, po.order_id
            """).fetchall()

            return [dict(row) for row in rows]

        finally:
            conn.close()

    # ======================================
    # APPROVE ORDER
    # ======================================

    def approve_order(
        self,
        order_id: int,
        actor: str,
        actor_role: str,
        comment: str = ""
    ) -> dict:

        return self._record_decision(
            order_id=order_id,
            decision="approved",
            actor=actor,
            actor_role=actor_role,
            comment=comment
        )

    # ======================================
    # REJECT ORDER
    # ======================================

    def reject_order(
        self,
        order_id: int,
        actor: str,
        actor_role: str,
        comment: str = ""
    ) -> dict:

        return self._record_decision(
            order_id=order_id,
            decision="rejected",
            actor=actor,
            actor_role=actor_role,
            comment=comment
        )

    # ======================================
    # RECORD HUMAN DECISION
    # ======================================

    def _record_decision(
        self,
        order_id: int,
        decision: str,
        actor: str,
        actor_role: str,
        comment: str
    ) -> dict:

        if actor_role != "manager":
            raise ApprovalError(
                "Only a manager can approve or reject an order."
            )

        if not actor.strip():
            raise ApprovalError(
                "A valid manager identity is required."
            )

        if decision not in {"approved", "rejected"}:
            raise ApprovalError(
                "Invalid approval decision."
            )

        if order_id <= 0:
            raise ApprovalError(
                "Invalid order ID."
            )

        actor = actor.strip()

        conn = get_connection()

        try:

            conn.execute("BEGIN IMMEDIATE")

            order = conn.execute("""
                SELECT *
                FROM purchase_orders
                WHERE order_id = ?
            """, (order_id,)).fetchone()

            if order is None:
                raise ApprovalError(
                    f"Order {order_id} does not exist."
                )

            if order["status"] != "pending_approval":
                raise ApprovalError(
                    f"Order {order_id} is not waiting for approval."
                )

            if not order["approval_required"]:
                raise ApprovalError(
                    "This order does not require approval."
                )

            decided_at = datetime.now(
                timezone.utc
            ).isoformat()

            approved_by = (
                actor if decision == "approved" else None
            )

            # Update purchase order status

            conn.execute("""
                UPDATE purchase_orders
                SET status = ?,
                    approved_by = ?
                WHERE order_id = ?
            """, (
                decision,
                approved_by,
                order_id
            ))

            # Store approval audit history

            conn.execute("""
                INSERT INTO approval_decisions (
                    order_id,
                    decision,
                    decided_by,
                    decided_at,
                    comment
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                order_id,
                decision,
                actor,
                decided_at,
                comment
            ))

            conn.commit()

            return {
                "order_id": order_id,
                "supplier_id": order["supplier_id"],
                "total_amount": order["total_amount"],
                "status": decision,
                "decided_by": actor,
                "decided_at": decided_at,
                "comment": comment
            }

        except Exception:
            conn.rollback()
            raise

        finally:
            conn.close()

    # ======================================
    # GET APPROVAL HISTORY
    # ======================================

    def get_approval_history(
        self,
        order_id: int
    ) -> list[dict]:

        conn = get_connection()

        try:

            rows = conn.execute("""
                SELECT *
                FROM approval_decisions
                WHERE order_id = ?
                ORDER BY decided_at
            """, (order_id,)).fetchall()

            return [dict(row) for row in rows]

        finally:
            conn.close()
