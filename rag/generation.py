from openai import OpenAI

from rag.config import (
    LLM_MAX_COMPLETION_TOKENS,
    LLM_MODEL,
    LLM_REASONING_EFFORT,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
)

client = OpenAI(
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL,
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
