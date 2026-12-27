import os
import sys

import httpx
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def get_required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"{name} is not set")
    return value


def main() -> None:
    # Windows consoles often default to cp1252, which can't print emoji etc.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if os.getenv("LANGSMITH_TRACING", "").lower() == "true":
        get_required_env("LANGSMITH_API_KEY")

    # Dev-only escape hatch. Keep SENSENOVA_VERIFY_SSL=true everywhere else.
    verify_ssl = os.getenv("SENSENOVA_VERIFY_SSL", "true").lower() == "true"

    client = OpenAI(
        base_url=os.getenv("SENSENOVA_BASE_URL", "https://token.sensenova.ai/v1"),
        api_key=get_required_env("SENSENOVA_API_KEY"),
        http_client=httpx.Client(verify=verify_ssl),
    )

    try:
        resp = client.chat.completions.create(
            model=get_required_env("SENSENOVA_MODEL"),
            messages=[{"role": "user", "content": "Hello! My name is Sanjay, what is my name"}],
        )
    except Exception as e:
        print(type(e).__name__, e)
        if e.__cause__:
            print("cause:", type(e.__cause__).__name__, e.__cause__)
        raise

    print("ANS : "+resp.choices[0].message.content)


if __name__ == "__main__":
    main()