
from datetime import date

from data.database import fetch_all, fetch_one

from models.schemas import (
    StockCheckInput,
    StockCheckOutput,
    LowStockInput,
    LowStockOutput,
    MaturityInput,
    MaturityWineOutput,
    MaturityOutput,
    MarginInput,
    MarginOutput
)


# ==========================================
# HELPER: BUILD STOCK INFORMATION
# ==========================================

def build_stock_output(row: dict) -> StockCheckOutput:

    stock = row["stock_quantity"]
    min_stock = row["min_stock"]
    target_stock = row["target_stock"]

    if stock == 0:
        status = "out_of_stock"

    elif stock <= min_stock:
        status = "low_stock"

    else:
        status = "in_stock"

    recommended_quantity = (
        max(0, target_stock - stock)
        if status != "in_stock"
        else 0
    )

    return StockCheckOutput(
        wine_id=row["wine_id"],
        name=row["name"],
        stock_quantity=stock,
        min_stock=min_stock,
        target_stock=target_stock,
        status=status,
        recommended_quantity=recommended_quantity
    )


# ==========================================
# TOOL 1: CHECK STOCK
# ==========================================

def check_stock(
    request: StockCheckInput
) -> StockCheckOutput:

    query = """
        SELECT wine_id, name, stock_quantity,
               min_stock, target_stock
        FROM wines
        WHERE wine_id = ?
    """

    row = fetch_one(query, (request.wine_id,))

    if row is None:
        raise LookupError(
            f"Wine with ID {request.wine_id} not found."
        )

    return build_stock_output(row)


# ==========================================
# TOOL 2: GET LOW STOCK WINES
# ==========================================

def get_low_stock_wines(
    request: LowStockInput
) -> LowStockOutput:

    query = """
        SELECT wine_id, name, stock_quantity,
               min_stock, target_stock
        FROM wines
        WHERE (
            stock_quantity <= min_stock
            OR stock_quantity = 0
        )
    """

    if not request.include_out_of_stock:
        query += " AND stock_quantity > 0"

    query += """
        ORDER BY stock_quantity ASC, wine_id ASC
        LIMIT ?
    """

    rows = fetch_all(query, (request.limit,))

    wines = [
        build_stock_output(row)
        for row in rows
    ]

    return LowStockOutput(wines=wines)


# ==========================================
# TOOL 3: MATURITY ALERTS
# ==========================================

def get_maturity_alerts(
    request: MaturityInput
) -> MaturityOutput:

    current_year = (
        request.reference_year
        if request.reference_year is not None
        else date.today().year
    )

    max_year = current_year + request.years_ahead

    query = """
        SELECT wine_id, name, vintage,
               stock_quantity,
               drinking_window_start,
               drinking_window_end
        FROM wines
        WHERE stock_quantity > 0
        AND drinking_window_end <= ?
        ORDER BY drinking_window_end ASC, wine_id ASC
    """

    rows = fetch_all(query, (max_year,))

    wines = []

    for row in rows:

        end_year = row["drinking_window_end"]

        if end_year < current_year:
            status = "past_optimal_window"

        elif end_year == current_year:
            status = "drink_now"

        else:
            status = "drink_soon"

        wine = MaturityWineOutput(
            **row,
            status=status
        )

        wines.append(wine)

    return MaturityOutput(
        reference_year=current_year,
        wines=wines
    )


# ==========================================
# TOOL 4: CALCULATE MARGIN
# ==========================================

def calculate_margin(
    request: MarginInput
) -> MarginOutput:

    query = """
        SELECT wine_id, name, purchase_price,
               selling_price, stock_quantity
        FROM wines
        WHERE wine_id = ?
    """

    row = fetch_one(query, (request.wine_id,))

    if row is None:
        raise LookupError(
            f"Wine with ID {request.wine_id} not found."
        )

    purchase_price = row["purchase_price"]
    selling_price = row["selling_price"]
    stock = row["stock_quantity"]

    gross_profit = selling_price - purchase_price

    margin_percentage = (
        gross_profit / selling_price * 100
        if selling_price > 0
        else None
    )

    markup_percentage = (
        gross_profit / purchase_price * 100
        if purchase_price > 0
        else None
    )

    return MarginOutput(
        **row,
        gross_profit=round(gross_profit, 2),

        margin_percentage=(
            round(margin_percentage, 2)
            if margin_percentage is not None
            else None
        ),

        markup_percentage=(
            round(markup_percentage, 2)
            if markup_percentage is not None
            else None
        ),

        potential_stock_profit=round(
            gross_profit * stock, 2
        )
    )
