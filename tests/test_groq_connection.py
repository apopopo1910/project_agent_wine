
import os
from time import perf_counter

from dotenv import load_dotenv
from groq import Groq


# Load API key

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing from .env")


# Initialize Groq client

client = Groq(api_key=api_key)

MODEL = "openai/gpt-oss-120b"


# Test connection

print("Testing Groq connection...")
print(f"Model: {MODEL}")

start = perf_counter()

response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {
            "role": "system",
            "content": "Tu es un assistant sommelier."
        },
        {
            "role": "user",
            "content": (
                "Quel type de vin conseillerais-tu "
                "avec un bar au beurre blanc ? "
                "Réponds en trois phrases maximum."
            )
        }
    ],
    temperature=0,
    reasoning_effort="low",
    max_completion_tokens=1024
)

duration = perf_counter() - start


# Display results

print("\nResponse:")
print(response.choices[0].message.content)

print("\nPerformance:")
print(f"Response time: {duration:.2f} seconds")

if response.usage:
    print(f"Input tokens: {response.usage.prompt_tokens}")
    print(f"Output tokens: {response.usage.completion_tokens}")
    print(f"Total tokens: {response.usage.total_tokens}")

print("\nGroq connection successful!")