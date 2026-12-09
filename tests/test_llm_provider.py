
from models.llm_provider import OllamaProvider

from pydantic import BaseModel, Field


provider = OllamaProvider()


# ==========================================
# TEST 1: TEXT GENERATION
# ==========================================

print("\nTEST 1 - Text generation")

response = provider.generate([
    {
        "role": "system",
        "content": "You are a helpful assistant."
    },
    {
        "role": "user",
        "content": "Explain what SQLite is in one sentence."
    }
])

print(response)

assert response.strip()


# ==========================================
# TEST 2: STRUCTURED GENERATION
# ==========================================

print("\nTEST 2 - Structured generation")


class WineDescription(BaseModel):

    color: str

    grape_variety: str

    serving_temperature: int = Field(
        ge=0,
        le=30
    )


response = provider.generate_structured(
    messages=[
        {
            "role": "user",
            "content": "Describe a classic Chablis wine."
        }
    ],
    output_schema=WineDescription
)

print(response.model_dump_json(indent=4))

assert isinstance(response, WineDescription)


print("\nAll tests passed!")
