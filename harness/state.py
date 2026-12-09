
from contextlib import closing

from data.database import (
    fetch_one,
    fetch_all,
    get_connection,
    execute_query
)

from models.schemas import (
    TaskState,
    TaskContext,
    TaskStatus,
    ToolResult,
    utc_now
)


# ==========================================
# ALLOWED STATUS TRANSITIONS
# ==========================================

ALLOWED_TRANSITIONS = {

    "created": {
        "running",
        "failed",
        "rejected"
    },

    "running": {
        "waiting_clarification",
        "waiting_approval",
        "completed",
        "failed",
        "rejected"
    },

    "waiting_clarification": {
        "running",
        "failed",
        "rejected"
    },

    "waiting_approval": {
        "running",
        "failed",
        "rejected"
    },

    "completed": set(),

    "failed": set(),

    "rejected": set()
}


# ==========================================
# STATE MANAGER
# ==========================================

class StateManager:


    # ======================================
    # CREATE TASK
    # ======================================

    def create_task(
        self,
        session_id: str,
        request: str
    ) -> TaskState:

        state = TaskState(
            session_id=session_id,
            request=request
        )

        execute_query("""
            INSERT INTO task_state (
                task_id,
                session_id,
                skill,
                status,
                request,
                context_json,
                retry_count,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            state.task_id,
            state.session_id,
            state.skill,
            state.status,
            state.request,
            state.context.model_dump_json(),
            state.retry_count,
            state.created_at,
            state.updated_at
        ))

        return state


    # ======================================
    # CONVERT DATABASE ROW TO TASK STATE
    # ======================================

    def _deserialize(self, row: dict) -> TaskState:

        data = row.copy()

        context_json = data.pop("context_json")

        data["context"] = (
            TaskContext.model_validate_json(context_json)
            if context_json
            else TaskContext()
        )

        return TaskState.model_validate(data)


    # ======================================
    # LOAD TASK
    # ======================================

    def load_task(self, task_id: str) -> TaskState:

        row = fetch_one("""
            SELECT *
            FROM task_state
            WHERE task_id = ?
        """, (task_id,))

        if row is None:
            raise LookupError(
                f"Task '{task_id}' not found."
            )

        return self._deserialize(row)


    # ======================================
    # SAVE TASK
    # ======================================

    def save_task(self, state: TaskState) -> TaskState:

        # Revalidate the complete state
        validated = TaskState.model_validate(
            state.model_dump()
        )

        new_updated_at = utc_now()

        with closing(get_connection()) as conn:

            with conn:

                conn.execute("BEGIN IMMEDIATE")

                current = conn.execute("""
                    SELECT *
                    FROM task_state
                    WHERE task_id = ?
                """, (validated.task_id,)).fetchone()

                if current is None:
                    raise LookupError("Task not found.")

                # Prevent stale state updates
                if current["updated_at"] != validated.updated_at:
                    raise ValueError(
                        "Task state is outdated. Reload it first."
                    )

                # Validate status transition
                old_status = current["status"]
                new_status = validated.status

                if old_status != new_status:

                    allowed = ALLOWED_TRANSITIONS[old_status]

                    if new_status not in allowed:
                        raise ValueError(
                            f"Invalid transition: "
                            f"{old_status} -> {new_status}"
                        )

                # Prevent modifications to task identity
                for field in (
                    "session_id",
                    "request",
                    "created_at"
                ):

                    if current[field] != getattr(
                        validated, field
                    ):
                        raise ValueError(
                            f"Cannot modify {field}."
                        )

                conn.execute("""
                    UPDATE task_state
                    SET skill = ?,
                        status = ?,
                        context_json = ?,
                        retry_count = ?,
                        updated_at = ?
                    WHERE task_id = ?
                """, (
                    validated.skill,
                    validated.status,
                    validated.context.model_dump_json(),
                    validated.retry_count,
                    new_updated_at,
                    validated.task_id
                ))

        state.updated_at = new_updated_at

        return state


    # ======================================
    # CHANGE TASK STATUS
    # ======================================

    def update_status(
        self,
        task_id: str,
        status: TaskStatus
    ) -> TaskState:

        state = self.load_task(task_id)

        state.status = status

        return self.save_task(state)


    # ======================================
    # ADD TOOL RESULT
    # ======================================

    def add_tool_result(
        self,
        task_id: str,
        result: ToolResult
    ) -> TaskState:

        state = self.load_task(task_id)

        if state.status != "running":
            raise ValueError(
                "Tool results require a running task."
            )

        state.context.tool_results.append(result)

        state.context.tool_call_count += 1

        return self.save_task(state)


    # ======================================
    # LIST SESSION TASKS
    # ======================================

    def list_session_tasks(
        self,
        session_id: str
    ) -> list[TaskState]:

        rows = fetch_all("""
            SELECT *
            FROM task_state
            WHERE session_id = ?
            ORDER BY created_at ASC
        """, (session_id,))

        return [
            self._deserialize(row)
            for row in rows
        ]
