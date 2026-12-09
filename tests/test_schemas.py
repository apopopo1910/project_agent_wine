from models.schemas import WineSearchInput
from pydantic import ValidationError

# Test 1: Valid input
print("TEST 1 - Valid input")

request = WineSearchInput(
    color="white",
    max_price=40
)

print(request.model_dump())


# Test 2: Invalid input
print("\nTEST 2 - Invalid input")

try:
    request = WineSearchInput(
        color="blue",
        max_price=-40
    )

except ValidationError as error:
    print(error)


# Test 3: Unknown parameter
print("\nTEST 3 - Unknown parameter")

try:
    request = WineSearchInput(
        color="red",
        discount=20
    )

except ValidationError as error:
    print(error)