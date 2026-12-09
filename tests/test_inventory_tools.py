
from tools.inventory_tools import (
    check_stock,
    get_low_stock_wines,
    get_maturity_alerts,
    calculate_margin
)

from models.schemas import (
    StockCheckInput,
    LowStockInput,
    MaturityInput,
    MarginInput
)


# ==========================================
# TEST 1: CHECK STOCK
# ==========================================

print("\nTEST 1 - Check stock")

result = check_stock(
    StockCheckInput(wine_id=1)
)

print(result.model_dump_json(indent=4))

assert result.wine_id == 1
assert result.stock_quantity >= 0


# ==========================================
# TEST 2: LOW STOCK WINES
# ==========================================

print("\nTEST 2 - Low stock wines")

result = get_low_stock_wines(
    LowStockInput()
)

print(f"Number of alerts: {len(result.wines)}")

for wine in result.wines:

    print(
        f"{wine.name} | "
        f"Stock: {wine.stock_quantity} | "
        f"Status: {wine.status} | "
        f"To order: {wine.recommended_quantity}"
    )

    assert wine.stock_quantity <= wine.min_stock

    assert wine.recommended_quantity == max(
        0, wine.target_stock - wine.stock_quantity
    )

assert result.wines


# ==========================================
# TEST 3: EXCLUDE OUT OF STOCK
# ==========================================

print("\nTEST 3 - Exclude out-of-stock wines")

result = get_low_stock_wines(
    LowStockInput(include_out_of_stock=False)
)

for wine in result.wines:
    assert wine.stock_quantity > 0

print(f"Number of wines: {len(result.wines)}")


# ==========================================
# TEST 4: MATURITY ALERTS
# ==========================================

print("\nTEST 4 - Maturity alerts")

result = get_maturity_alerts(
    MaturityInput(
        reference_year=2026,
        years_ahead=1
    )
)

for wine in result.wines:

    print(
        f"{wine.name} | "
        f"Vintage: {wine.vintage} | "
        f"Optimal until: {wine.drinking_window_end} | "
        f"Status: {wine.status}"
    )

    assert wine.drinking_window_end <= 2027
    assert wine.stock_quantity > 0


# ==========================================
# TEST 5: CALCULATE MARGIN
# ==========================================

print("\nTEST 5 - Calculate margin")

result = calculate_margin(
    MarginInput(wine_id=1)
)

print(result.model_dump_json(indent=4))

assert result.gross_profit == round(
    result.selling_price - result.purchase_price,
    2
)

assert result.potential_stock_profit == round(
    (result.selling_price - result.purchase_price)
    * result.stock_quantity,
    2
)


# ==========================================
# TEST 6: UNKNOWN WINE
# ==========================================

print("\nTEST 6 - Unknown wine")

try:
    check_stock(StockCheckInput(wine_id=9999))

except LookupError as error:
    print(f"Expected error: {error}")

else:
    raise AssertionError("Expected a LookupError")


print("\nAll tests passed!")
