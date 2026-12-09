
import json

from pathlib import Path
from datetime import datetime, timezone

from config import (
    TRACE_ENABLED,
    TRACE_FILE
)


# ==========================================
# TRACE LOGGER
# ==========================================

class TraceLogger:

    def __init__(
        self,
        file_path: str = TRACE_FILE,
        enabled: bool = TRACE_ENABLED
    ):

        self.file_path = Path(file_path)
        self.enabled = enabled

        if self.enabled:

            self.file_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )


    def log(
        self,
        task_id: str,
        event: str,
        **details
    ) -> None:

        if not self.enabled:
            return

        record = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "task_id": task_id,

            "event": event,

            "details": details
        }

        with self.file_path.open(
            "a",
            encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )
