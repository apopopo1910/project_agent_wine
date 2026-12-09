
import sqlite3
import tempfile

from pathlib import Path
from contextlib import closing

import data.database as db

from harness.state import StateManager
from harness.tool_registry import build_tool_registry
from models.schemas import ToolCall


original_db = db.DB_PATH


with tempfile.TemporaryDirectory() as temp_dir:

    test_db = Path(temp_dir) / "test_restaurant.db"

    # Create a temporary database copy
    with closing(sqlite3.connect(original_db)) as source:
        with closing(sqlite3.connect(test_db)) as target:
            source.backup(target)

    db.DB_PATH = test_db

    try:

        manager = StateManager()
        registry = build_tool_registry()


        # ==================================
        # TEST 1: CREATE TASK
        # ==================================

        print("\nTEST 1 - Create task")

        state = manager.create_task(
            session_id="test_session",
            request="Quel vin avec du poisson ?"
        )

        task_id = state.task_id

        print(state.model_dump_json(indent=4))

        assert state.status == "created"
        assert state.skill is None
        assert state.context.tool_call_count == 0

        print("PASS")


        # ==================================
        # TEST 2: SELECT SKILL
        # ==================================

        print("\nTEST 2 - Select skill")

        state.skill = "wine_pairing"
        state.status = "running"

        manager.save_task(state)

        loaded = manager.load_task(task_id)

        assert loaded.skill == "wine_pairing"
        assert loaded.status == "running"

        print("PASS")


        # ==================================
        # TEST 3: WAIT FOR CLARIFICATION
        # ==================================

        print("\nTEST 3 - Wait for clarification")

        question = "Quel poisson souhaitez-vous servir ?"

        loaded.context.clarification_question = question

        loaded.context.messages.extend([
            {
                "role": "user",
                "content": loaded.request
            },
            {
                "role": "assistant",
                "content": question
            }
        ])

        loaded.status = "waiting_clarification"

        manager.save_task(loaded)

        print("Status:", loaded.status)
        print("Question:", question)

        print("PASS")


        # ==================================
        # TEST 4: PERSISTENCE AND RESUME
        # ==================================

        print("\nTEST 4 - Persistence and resume")

        # Simulate a new application instance
        new_manager = StateManager()

        resumed = new_manager.load_task(task_id)

        assert resumed.status == "waiting_clarification"

        assert resumed.context.clarification_question == question

        resumed.context.messages.append({
            "role": "user",
            "content": "Un bar au beurre blanc."
        })

        resumed.context.clarification_question = None
        resumed.status = "running"

        new_manager.save_task(resumed)

        print("Resumed task:", resumed.task_id)
        print("Status:", resumed.status)

        assert resumed.task_id == task_id
        assert len(resumed.context.messages) == 3

        print("PASS")


        # ==================================
        # TEST 5: SAVE REAL TOOL RESULT
        # ==================================

        print("\nTEST 5 - Save tool result")

        result = registry.execute(
            ToolCall(
                tool_name="check_stock",
                arguments={"wine_id": 1}
            ),
            allowed_tools={"check_stock"}
        )

        assert result.success is True

        state = manager.add_tool_result(
            task_id,
            result
        )

        assert state.context.tool_call_count == 1
        assert len(state.context.tool_results) == 1

        print(state.context.model_dump_json(indent=4))

        print("PASS")


        # ==================================
        # TEST 6: COMPLETE TASK
        # ==================================

        print("\nTEST 6 - Complete task")

        state.context.final_response = (
            "Test response."
        )

        state.status = "completed"

        manager.save_task(state)

        loaded = manager.load_task(task_id)

        assert loaded.status == "completed"

        assert loaded.context.final_response == (
            "Test response."
        )

        print("PASS")


        # ==================================
        # TEST 7: INVALID STATUS TRANSITION
        # ==================================

        print("\nTEST 7 - Invalid status transition")

        try:

            manager.update_status(
                task_id,
                "running"
            )

        except ValueError as error:

            print("Expected error:", error)

        else:

            raise AssertionError(
                "Invalid transition should be rejected."
            )

        assert manager.load_task(task_id).status == (
            "completed"
        )

        print("PASS")


        # ==================================
        # TEST 8: WAITING FOR APPROVAL
        # ==================================

        print("\nTEST 8 - Waiting for approval")

        order_task = manager.create_task(
            session_id="test_session",
            request="Prepare une commande fournisseur."
        )

        order_task.skill = "supplier_order"
        order_task.status = "running"

        manager.save_task(order_task)

        order_task.status = "waiting_approval"

        manager.save_task(order_task)

        loaded = manager.load_task(
            order_task.task_id
        )

        assert loaded.status == "waiting_approval"

        # Cannot bypass approval by completing the task
        try:

            manager.update_status(
                order_task.task_id,
                "completed"
            )

        except ValueError as error:

            print("Expected error:", error)

        else:

            raise AssertionError(
                "Invalid transition should be rejected."
            )

        print("PASS")


        # ==================================
        # TEST 9: LIST SESSION TASKS
        # ==================================

        print("\nTEST 9 - List session tasks")

        tasks = manager.list_session_tasks(
            "test_session"
        )

        for task in tasks:
            print(task.skill, "|", task.status)

        assert len(tasks) == 2

        print("PASS")


        # ==================================
        # TEST 10: UNKNOWN TASK
        # ==================================

        print("\nTEST 10 - Unknown task")

        try:

            manager.load_task("unknown_task")

        except LookupError as error:

            print("Expected error:", error)

        else:

            raise AssertionError(
                "Unknown task should be rejected."
            )

        print("PASS")


        # ==================================
        # TEST 11: STALE STATE PROTECTION
        # ==================================

        print("\nTEST 11 - Stale state protection")

        first = manager.load_task(
            order_task.task_id
        )

        second = manager.load_task(
            order_task.task_id
        )

        first.context.error_message = "Test update"

        manager.save_task(first)

        try:

            manager.save_task(second)

        except ValueError as error:

            print("Expected error:", error)

        else:

            raise AssertionError(
                "Outdated state should be rejected."
            )

        print("PASS")


        print("\nAll tests passed!")

    finally:

        db.DB_PATH = original_db


print("Original database unchanged.")
