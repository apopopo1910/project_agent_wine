
import unicodedata

from data.database import fetch_all, fetch_one

from models.schemas import (
    WineSearchInput,
    WineSearchOutput,
    WineDetailsInput,
    WineOutput,
    DishSearchInput,
    DishSearchOutput,
    DishOutput
)


# ==========================================
# TOOL 1: SEARCH WINES
# ==========================================

def search_wines(
    request: WineSearchInput
) -> WineSearchOutput:
    """Search wines using optional filtering criteria."""

    query = "SELECT * FROM wines WHERE 1 = 1"
    params = []

    # Filter by color
    if request.color is not None:
        query += " AND color = ?"
        params.append(request.color)

    # Filter by region
    if request.region is not None:
        query += " AND region LIKE ?"
        params.append(f"%{request.region}%")

    # Filter by grape variety
    if request.grape_variety is not None:
        query += " AND grape_variety LIKE ?"
        params.append(f"%{request.grape_variety}%")

    # Filter by maximum price
    if request.max_price is not None:
        query += " AND selling_price <= ?"
        params.append(request.max_price)

    # Filter by body
    if request.body is not None:
        query += " AND body = ?"
        params.append(request.body)

    # Filter by acidity
    if request.acidity is not None:
        query += " AND acidity = ?"
        params.append(request.acidity)

    # Filter by sweetness
    if request.sweetness is not None:
        query += " AND sweetness = ?"
        params.append(request.sweetness)

    # Exclude out-of-stock wines
    if request.in_stock_only:
        query += " AND stock_quantity > 0"

    # Sort results and limit the number of wines
    query += " ORDER BY selling_price ASC, wine_id ASC LIMIT ?"
    params.append(request.limit)

    # Execute SQL query
    rows = fetch_all(query, tuple(params))

    # Validate output
    wines = [
        WineOutput.model_validate(row)
        for row in rows
    ]

    return WineSearchOutput(wines=wines)


# ==========================================
# TOOL 2: GET WINE DETAILS
# ==========================================

def get_wine_details(
    request: WineDetailsInput
) -> WineOutput:
    """Retrieve detailed information about a specific wine."""

    query = """
        SELECT *
        FROM wines
        WHERE wine_id = ?
    """

    row = fetch_one(query, (request.wine_id,))

    if row is None:
        raise LookupError(
            f"Wine with ID {request.wine_id} not found."
        )

    return WineOutput.model_validate(row)


# ==========================================
# HELPER: NORMALIZE TEXT
# ==========================================

def normalize_text(text: str) -> str:
    """Normalize text for case and accent insensitive search."""

    text = unicodedata.normalize("NFD", text)

    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )

    return text.casefold().strip()


# ==========================================
# TOOL 3: GET DISH DETAILS
# ==========================================

def get_dish_details(
    request: DishSearchInput
) -> DishSearchOutput:
    """Search dishes by full or partial name."""

    rows = fetch_all("""
        SELECT *
        FROM dishes
        ORDER BY name
    """)

    search_term = normalize_text(request.name)

    dishes = [
        DishOutput.model_validate(row)
        for row in rows
        if search_term
        and search_term in normalize_text(row["name"])
    ]

    return DishSearchOutput(dishes=dishes)
