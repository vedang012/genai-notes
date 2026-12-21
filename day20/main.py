"""A small terminal restaurant-delivery workflow built with LangGraph and Groq."""

import os
import random
import re
import sys
import time
from typing import TypedDict
from dotenv import load_dotenv

from groq import Groq
from langgraph.graph import END, START, StateGraph

from menu import menu


class State(TypedDict, total=False):
    order_text: str
    dish_key: str
    quantity: int
    total_price: int
    order_valid: bool
    wants_order: bool
    cooking_passed: bool
    partner_available: bool
    assistant_message: str
    refund_reason: str

load_dotenv()  # Load environment variables from .env file




client = Groq(api_key=os.environ["GROQ_API_KEY"]) if os.getenv("GROQ_API_KEY") else None


def llm_text(prompt: str) -> str:
    """Ask Groq for a short customer-facing message."""
    if client is None:
        raise RuntimeError("GROQ_API_KEY is required. Set it before starting the application.")
    result = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a polite restaurant delivery assistant. Reply in one or two short "
                    "sentences. Stay strictly within restaurant ordering, order status, delivery, "
                    "and refunds. Never invent menu items, prices, availability, or order outcomes."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.4,
        max_tokens=120,
    )
    return (result.choices[0].message.content or "").strip()


def take_order(state: State) -> State:
    """Read a dish and quantity, or let the customer leave."""
    if not state.get("assistant_message"):
        welcome = llm_text(
            "Welcome the customer to our restaurant and ask what dish and quantity they would like. "
            "Mention that they can type 'menu' to see the menu or 'quit' to leave."
        )
        print(f"\nRestaurant: {welcome}")

    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nThanks for visiting. Goodbye!")
            return {"wants_order": False}
        if not text:
            print("Please enter a menu item and quantity, or type 'menu' or 'quit'.")
            continue
        if text.lower() in {"quit", "exit", "no", "no thanks", "cancel"}:
            print("Thanks for visiting. Goodbye!")
            return {"wants_order": False}
        if text.lower() in {"menu", "show menu", "what's on the menu"}:
            print("\nMenu:")
            for item in menu.values():
                print(f"  {item['dish']}: ₹{item['price']} (available: {item['available_quantity']})")
            continue

        # Require a clear menu dish plus a positive integer, so unrelated text is rejected.
        normalized = text.lower()
        matched_key = next((key for key in menu if key in normalized), None)
        numbers = re.findall(r"\d+", normalized)
        if matched_key is None or len(numbers) != 1:
            print("I can only take an order from our menu. Enter a menu dish and quantity (for example, '2 veg biryani'), or type 'menu' or 'quit'.")
            continue
        quantity = int(numbers[0])
        if quantity < 1:
            print("Quantity must be at least 1. Please enter a menu dish and quantity.")
            continue
        item = menu[matched_key]
        if quantity > item["available_quantity"]:
            message = llm_text(
                f"The customer requested {quantity} {item['dish']}, but only {item['available_quantity']} are available. "
                "Apologize, state the available amount, and ask if they want to try another order or quit."
            )
            print(f"Restaurant: {message}")
            continue
        menu[matched_key]["available_quantity"] -= quantity
        total = item["price"] * quantity
        print(f"Order accepted: {quantity} x {item['dish']} — ₹{total}.")
        return {
            "order_text": text,
            "dish_key": matched_key,
            "quantity": quantity,
            "total_price": total,
            "order_valid": True,
            "assistant_message": "",
        }


def llm_response(state: State) -> State:
    item = menu[state["dish_key"]]
    message = llm_text(
        f"Confirm that the order for {state['quantity']} {item['dish']} was accepted. Total is ₹{state['total_price']}. "
        "Say the kitchen is preparing it."
    )
    print(f"Restaurant: {message}")
    return {"assistant_message": message}


def cooking(state: State) -> State:
    passed = random.random() > 0.10
    if passed:
        print("Kitchen: Your order is ready for pickup.")
        return {"cooking_passed": True}
    print("Kitchen: Something went wrong while preparing your order.")
    return {"cooking_passed": False, "refund_reason": "the kitchen could not prepare the order"}


def delivery_partner(state: State) -> State:
    available = random.random() > 0.15
    if not available:
        print("Restaurant: No delivery partner is available right now.")
        return {"partner_available": False, "refund_reason": "no delivery partner was available"}

    item = menu[state["dish_key"]]
    message = llm_text(
        f"A delivery partner has picked up {state['quantity']} {item['dish']}. Tell the customer delivery takes 5 seconds.",
    )
    print(f"Restaurant: {message}")
    for remaining in range(5, 0, -1):
        print(f"Delivering in {remaining} second{'s' if remaining != 1 else ''}...", flush=True)
        time.sleep(1)
    print(f"Restaurant: Delivered! Enjoy your {item['dish']}.")
    return {"partner_available": True}


def refund(state: State) -> State:
    amount = state.get("total_price", 0)
    reason = state.get("refund_reason", "the order could not be completed")
    message = llm_text(f"The order could not be completed because {reason}. Confirm a full refund of ₹{amount}.")
    print(f"Restaurant: {message}")
    # Return the reserved inventory when the kitchen or delivery cannot complete the order.
    if state.get("dish_key"):
        menu[state["dish_key"]]["available_quantity"] += state.get("quantity", 0)
    return {"assistant_message": message}


def after_order(state: State) -> str:
    if not state.get("wants_order", True):
        return END
    return "llm_response" if state.get("order_valid") else "take_order"


def after_cooking(state: State) -> str:
    return "delivery_partner" if state.get("cooking_passed") else "refund"


def after_delivery(state: State) -> str:
    return END if state.get("partner_available") else "refund"


builder = StateGraph(State)
builder.add_node("take_order", take_order)
builder.add_node("LLM_response", llm_response)
builder.add_node("cooking", cooking)
builder.add_node("delivery_partner", delivery_partner)
builder.add_node("refund", refund)
builder.add_edge(START, "take_order")
builder.add_conditional_edges("take_order", after_order, {"llm_response": "LLM_response", "take_order": "take_order", END: END})
builder.add_edge("LLM_response", "cooking")
builder.add_conditional_edges("cooking", after_cooking, {"delivery_partner": "delivery_partner", "refund": "refund"})
builder.add_conditional_edges("delivery_partner", after_delivery, {"refund": "refund", END: END})
builder.add_edge("refund", END)
graph = builder.compile()


if __name__ == "__main__":
    if client is None:
        raise SystemExit("GROQ_API_KEY is required. Set it before starting the application.")
    try:
        graph.invoke({})
    except Exception as exc:
        print(f"Application error: {exc}", file=sys.stderr)
        raise
