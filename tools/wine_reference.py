"""Read-only resolution of wine names against the cellar catalogue."""
import re
import unicodedata
from collections.abc import Iterable, Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


def normalize_reference(value: str) -> str:
    text = unicodedata.normalize("NFKD", value.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.replace("œ", "oe").replace("æ", "ae")
    return " ".join(re.findall(r"[^\W_]+", text))


class ReferenceSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class WineReferenceInput(ReferenceSchema):
    name: str = Field(min_length=2, max_length=150,
                      description="Wine name or partial name as supplied by the user; no invented qualifiers.")
    vintage: int | None = Field(default=None, strict=True, ge=1000, le=9999,
                                description="Only when the user explicitly specifies a vintage.")
    producer: str | None = Field(default=None, min_length=2, max_length=150,
                                 description="Only when the user explicitly specifies a producer.")


class WineReferenceCandidate(ReferenceSchema):
    wine_id: int = Field(gt=0)
    name: str
    producer: str
    vintage: int
    appellation: str
    supplier_id: int = Field(gt=0)


class WineReferenceOutput(ReferenceSchema):
    status: Literal["not_found", "unique", "ambiguous"]
    candidates: list[WineReferenceCandidate]


def matches(query: str, candidate: str) -> bool:
    """Match complete words in order, allowing omitted words between them."""
    wanted = normalize_reference(query).split()
    if not wanted:
        return False
    words = iter(normalize_reference(candidate).split())
    return all(any(word == token for word in words) for token in wanted)


def select_references(request: WineReferenceInput,
                      rows: Iterable[Mapping]) -> WineReferenceOutput:
    if not normalize_reference(request.name):
        raise ValueError("Wine name must contain letters or digits.")
    if request.producer is not None and not normalize_reference(request.producer):
        raise ValueError("Producer must contain letters or digits.")
    candidates = []
    for row in rows:
        if not matches(request.name, row["name"]):
            continue
        if request.vintage is not None and row["vintage"] != request.vintage:
            continue
        if request.producer is not None and not matches(request.producer, row["producer"]):
            continue
        candidates.append(WineReferenceCandidate.model_validate(dict(row)))
    # Exact names appear first; never discard other matching references.
    candidates.sort(key=lambda c: (normalize_reference(c.name) != normalize_reference(request.name),
                                   normalize_reference(c.name), -c.vintage, c.wine_id))
    status = "not_found" if not candidates else "unique" if len(candidates) == 1 else "ambiguous"
    return WineReferenceOutput(status=status, candidates=candidates)


def resolve_wine_reference(request: WineReferenceInput) -> WineReferenceOutput:
    from data.database import fetch_all

    # Include wines with zero stock: identity resolution is not stock filtering.
    # No LIMIT: silently truncating the candidates can hide ambiguity.
    rows = fetch_all("""
        SELECT wine_id, name, producer, vintage, appellation, supplier_id
        FROM wines
    """)
    return select_references(request, rows)


def register_wine_reference(registry):
    """Register using the project's existing ToolDefinition contract."""
    from harness.tool_registry import ToolDefinition

    registry.register(ToolDefinition(
        name="resolve_wine_reference",
        description=(
            "Find catalogue wine IDs by complete or partial wine name, including "
            "out-of-stock wines. Use the user's actual name before asking for an ID. "
            "Returns all matches, with status not_found, unique or ambiguous. "
            "For ambiguous singular requests ask which reference; never guess. "
            "For unique matches use the returned ID with the appropriate business tool. "
            "For explicit plural or aggregate requests use all relevant candidates. "
            "Do not invent vintage or producer filters."
        ),
        function=resolve_wine_reference,
        input_schema=WineReferenceInput,
        output_schema=WineReferenceOutput,
        read_only=True,
    ))
