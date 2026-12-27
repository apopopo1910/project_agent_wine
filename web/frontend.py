"""Serve the custom local web interface without changing the tested API."""
from pathlib import Path
import json
from fastapi import HTTPException
from fastapi.responses import FileResponse
from web.api import create_app

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
ARTIFACTS = ROOT / "artifacts"
REPORT = ARTIFACTS / "evaluation_results_comparaison_scored.json"
PLOTS = (
    "01_overall_score", "02_score_by_category", "03_score_by_dimension",
    "04_token_consumption", "05_execution_time", "06_llm_and_tool_calls",
)


def create_frontend_app(workflow_factory=None, report_path=REPORT):
    app = create_app() if workflow_factory is None else create_app(workflow_factory)
    # Serve only explicitly allowlisted browser assets.

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/assets/style.css", include_in_schema=False)
    def stylesheet():
        return FileResponse(WEB / "style.css", media_type="text/css")

    @app.get("/assets/app.js", include_in_schema=False)
    def javascript():
        return FileResponse(WEB / "app.js", media_type="application/javascript")

    @app.get("/api/evaluation")
    def evaluation():
        try:
            document = json.loads(Path(report_path).read_text(encoding="utf-8-sig"))
            summary = document["review_summary"]
            if not all(name in summary for name in ("baseline", "harness")):
                raise ValueError("comparison is missing an agent")
            return {"run_id": document["run_id"], "summary": summary,
                    "limitation": document.get("evaluation_limitation", ""),
                    "plots": [name for name in PLOTS if (ARTIFACTS / "plots" / f"{name}.png").is_file()]}
        except FileNotFoundError:
            raise HTTPException(404, "Scored evaluation report not found.")
        except (ValueError, KeyError, TypeError):
            raise HTTPException(422, "Scored evaluation report has an unexpected format.")

    @app.get("/plots/{name}.png", include_in_schema=False)
    def plot(name: str):
        if name not in PLOTS:
            raise HTTPException(404, "Unknown plot.")
        path = ARTIFACTS / "plots" / f"{name}.png"
        if not path.is_file():
            raise HTTPException(404, "Plot not found.")
        return FileResponse(path, media_type="image/png")

    return app


app = create_frontend_app()
