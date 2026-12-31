import os

from dotenv import load_dotenv

load_dotenv()

# --- SSL fix for LangSmith tracing (corporate proxy / missing local issuer cert) ---
# "unable to get local issuer certificate" = Python's certifi bundle doesn't contain
# your proxy's root CA. Preferred fix: use the OS trust store (pip install truststore).
# Fallbacks: set SSL_CERT_FILE / REQUESTS_CA_BUNDLE in .env to your corporate CA .pem.
# To skip tracing entirely: LANGSMITH_TRACING=false (and LANGCHAIN_TRACING_V2=false).
try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

if os.getenv("CUSTOM_CA_BUNDLE"):
    os.environ.setdefault("SSL_CERT_FILE", os.environ["CUSTOM_CA_BUNDLE"])
    os.environ.setdefault("REQUESTS_CA_BUNDLE", os.environ["CUSTOM_CA_BUNDLE"])

import ollama
from langsmith import traceable

MAX_ITERATIONS = 5
MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")


# --- Tools ---


@traceable(run_type="tool")
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
    print(f"    >> Executing get_product_price(product='{product}')")
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}
    return prices.get(product.lower().strip(), 0)


@traceable(run_type="tool")
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available tiers: bronze, silver, gold."""
    print(f"    >> Executing apply_discount(price={price}, discount_tier='{discount_tier}')")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier.lower().strip(), 0)
    return round(price * (1 - discount / 100), 2)


tools_for_llm = [
    {
        "type": "function",
        "function": {
            "name": "get_product_price",
            "description": "Look up the price of a product in the catalog.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {
                        "type": "string",
                        "description": "The product name, e.g. 'laptop', 'headphones', 'keyboard'",
                    },
                },
                "required": ["product"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_discount",
            "description": "Apply a discount tier to a price and return the final price. Available tiers: bronze, silver, gold.",
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {"type": "number", "description": "The original price"},
                    "discount_tier": {
                        "type": "string",
                        "description": "The discount tier: 'bronze', 'silver', or 'gold'",
                    },
                },
                "required": ["price", "discount_tier"],
            },
        },
    },
]

TOOLS = {
    "get_product_price": get_product_price,
    "apply_discount": apply_discount,
}


@traceable(name="Ollama Chat", run_type="llm")
def ollama_chat_traced(messages):
    return ollama.chat(model=MODEL, tools=tools_for_llm, messages=messages)


SYSTEM_PROMPT = (
    "You are a helpful shopping assistant. "
    "You have access to a product catalog tool and a discount tool.\n\n"
    "STRICT RULES — you must follow these exactly:\n"
    "1. NEVER guess or assume any product price. "
    "You MUST call get_product_price first to get the real price.\n"
    "2. Only call apply_discount AFTER you have received a price from "
    "get_product_price. Pass the exact price returned by get_product_price — "
    "do NOT pass a made-up number.\n"
    "3. NEVER calculate discounts yourself using math. "
    "Always use the apply_discount tool.\n"
    "4. If the user does not specify a discount tier, ask them which tier "
    "to use — do NOT assume one."
)


@traceable(name="Ollama Agent Loop")
def run_agent(question: str):
    print(f"Question: {question}")
    print("=" * 60)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} ---")

        response = ollama_chat_traced(messages=messages)
        ai_message = response.message
        tool_calls = ai_message.tool_calls

        if not tool_calls:
            print(f"\nFinal Answer: {ai_message.content}")
            return ai_message.content

        # Force one tool per iteration; append the assistant turn BEFORE the tool result
        tool_call = tool_calls[0]
        tool_name = tool_call.function.name
        tool_args = dict(tool_call.function.arguments)
        print(f"  [Tool Selected] {tool_name} with args: {tool_args}")

        messages.append(ai_message)

        tool_fn = TOOLS.get(tool_name)
        if tool_fn is None:
            observation = f"Error: tool '{tool_name}' not found"
        else:
            try:
                observation = tool_fn(**tool_args)
            except TypeError as e:  # model passed bad/missing args
                observation = f"Error calling {tool_name}: {e}"

        print(f"  [Tool Result] {observation}")
        messages.append(
            {"role": "tool", "tool_name": tool_name, "content": str(observation)}
        )

    print("ERROR: Max iterations reached without a final answer")
    return None


if __name__ == "__main__":
    print("Hello Ollama Agent (manual tool loop)!")
    print()
    run_agent("What is the price of a keyboard after applying a gold discount?")