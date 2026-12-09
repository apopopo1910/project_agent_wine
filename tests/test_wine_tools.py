
from tools.wine_tools import (
    search_wines,
    get_wine_details,
    get_dish_details
)

from models.schemas import (
    WineSearchInput,
    WineDetailsInput,
    DishSearchInput
)


# ==========================================
# TEST 1: SEARCH WINES
# ==========================================

print("\nTEST 1 - White wines under 40 euros")

request = WineSearchInput(
    color="white",
    max_price=40,
    in_stock_only=True
)

result = search_wines(request)

print(f"Number of wines found: {len(result.wines)}")

for wine in result.wines:
    print(
        f"{wine.wine_id} | {wine.name} | "
        f"{wine.selling_price} EUR | "
        f"Stock: {wine.stock_quantity}"
    )

    assert wine.color == "white"
    assert wine.selling_price <= 40
    assert wine.stock_quantity > 0

assert result.wines, "No matching wines found in test data"


# ==========================================
# TEST 2: GET WINE DETAILS
# ==========================================

print("\nTEST 2 - Wine details")

request = WineDetailsInput(wine_id=1)

result = get_wine_details(request)

print(result.model_dump_json(indent=4))

assert result.wine_id == 1


# ==========================================
# TEST 3: SEARCH DISH
# ==========================================

print("\nTEST 3 - Dish search")

request = DishSearchInput(name="bar")

result = get_dish_details(request)

for dish in result.dishes:
    print(dish.model_dump_json(indent=4))

assert result.dishes, "No matching dish found"


# ==========================================
# TEST 4: NON-EXISTENT WINE
# ==========================================

print("\nTEST 4 - Non-existent wine")

try:
    request = WineDetailsInput(wine_id=9999)
    get_wine_details(request)

except LookupError as error:
    print(f"Expected error: {error}")

else:
    raise AssertionError("Expected a LookupError")


# ==========================================
# TEST 5: NO MATCHING WINES
# ==========================================

print("\nTEST 5 - No matching wines")

request = WineSearchInput(
    color="red",
    max_price=1
)

result = search_wines(request)

print(f"Number of wines found: {len(result.wines)}")
print(result.model_dump())

assert result.wines == []

print("\nAll tests passed!")
