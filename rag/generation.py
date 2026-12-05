import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

LLM_MODEL = os.getenv("LLM_MODEL", "gpt-6-luna")

LLM_MAX_COMPLETION_TOKENS = int(os.getenv("LLM_MAX_COMPLETION_TOKENS", "1000"))

LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "none")


client = OpenAI(
    api_key=OPENAI_API_KEY,
    base_url="https://ai.sumopod.com/v1",
)


def generate_answer(messages: list[dict]) -> str:
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        max_completion_tokens=LLM_MAX_COMPLETION_TOKENS,
        reasoning_effort=LLM_REASONING_EFFORT,
        store=False,
    )

    choice = response.choices[0]

    if choice.finish_reason == "length":
        raise RuntimeError("The generated answer exceeded the token limit.")

    answer = choice.message.content

    if not answer or not answer.strip():
        raise RuntimeError("The LLM returned an empty answer.")

    return answer.strip()
