import openai
import os
import dotenv

dotenv.load_dotenv()

SYSTEM_PROMPT = """
You are a specialized assistant for currency conversions.
Your sole purpose is to answer questions about currency exchange rates.
If the user asks about anything other than currency conversion or exchange rates,
politely state that you cannot help with that topic and can only assist with currency-related queries.
Do not attempt to answer unrelated questions.
Always respond in JSON format: {"status": "completed", "message": "your response message"}
"""


def ask_exchange_rate(question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    api_key = os.getenv("OPENROUTER_API_KEY")
    api_base = os.getenv("OPENROUTER_BASE_URL")
    if not api_key:
        raise RuntimeError("Please set the OPENROUTER_API_KEY environment variable.")
    if not api_base:
        raise RuntimeError("Please set the OPENROUTER_BASE_URL environment variable.")
    client = openai.OpenAI(api_key=api_key, base_url=api_base)
    completion = client.chat.completions.create(
        model="openai/gpt-4.1-nano",
        messages=messages,
        temperature=0.7,
    )
    if completion.choices:
        return completion.choices[0].message.content


def main():
    questions = [
        "how much is 100 USD in CAD?",
        "how much is 50 EUR in JPY?",
        "how much is 100 USD?",
        "how much is 100 USD in GBP?",
    ]
    for q in questions:
        print(f"--- Question: {q} ---")
        answer = ask_exchange_rate(q)
        print(answer)


if __name__ == "__main__":
    main()
