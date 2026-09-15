from menu import menu

from typing import TypedDict
import random
import os
import json

from groq import Groq
from dotenv import load_dotenv

from langgraph.graph import START, END, StateGraph

# state

class State(TypedDict):
    user_query:str
    valid_query: bool
    dish:str
    quantity:int

    order_status:str
    cook_status:str
    serve_status:str

    retry_count:int

# nodes

def llm_node(state: State) -> dict:
    query = state["user_query"]
    result = llm(query)

    if not result["valid"]:
        return {
            "valid_query": False
        }

    return {
                "valid_query": result["valid"],
                "dish": result["dish"],
                "quantity": result["quantity"]
           }
    

def order_node(state: State) -> dict:
    result = take_order(dish = state["dish"], quantity = state["quantity"])
    return {
                "order_status":  result
           }
    

def cook_node(state: State) -> dict:
    result = cook(dish = state["dish"], quantity = state["quantity"])
    return {
       "cook_status": result 
    }

def serve_node(state: State) -> dict:
    result = serve(dish = state["dish"], quantity = state["quantity"])
    return {
        "serve_status": result
    }

def get_new_query_node(state: State) -> dict:
    new_query = input("Enter a new order: ")

    return {
        "user_query": new_query
    }

# tools

def take_order(dish:str, quantity:int):

    menu_item = menu.get(dish)
    if menu_item is None:
        print("item not found in the menu")
        return "NA"    

    menu_item_quantity = menu_item["quantity"]


    if menu_item_quantity < quantity:
        print("try reducing the quantity")
        return "REDUCE THE QUANTITY"

    menu_item["quantity"] -= quantity
    print("order successful")
    return "SUCCESS"

    

def cook(dish:str, quantity:int):
    if random.choice([True, False]):
        print("cooking successful")
        return "SUCCESS"

    print("cooking failed")
    menu.get(dish)["quantity"] += quantity
    return "FAILED"

def serve(dish:str, quantity:int):
    return "SUCCESS"


# groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("API KEY NOT FOUND")

client = Groq(api_key = api_key)
model = "openai/gpt-oss-120b"

query = str(input("ASK LLM: "))

def llm(query):

    sysprompt = f"""
    You are a restaurant waiter agent.

    Your task is to understand a customer's food order and return a JSON object with:
    - "dish": the exact dish name requested by the user
    - "quantity": the number of units requested

    Rules:
    - Be accurate and concise.
    - Use only the dish names available in the restaurant menu.
    - If the dish is unclear, ask for clarification.
    - If the quantity is missing, ask for it.
    - Return valid JSON only, with no extra text.
    - If the query is invalid or unrelated then set valid = False in the output.

    Example output : 

    {{
    "valid": true,
    "dish": "chicken burger",
    "quantity": 2
    }}

    Only use one of these dish names:
    
    {list(menu.keys())}
    """

    messages = [
        {
            "role": "system",
            "content": sysprompt
        }, 

        {
            "role": "user",
            "content": query
        }
    ]

    response = client.chat.completions.create(messages = messages, model = model, response_format = {"type": "json_object"})

    return json.loads(response.choices[0].message.content)

# graph

def llm_condition(state: State):
    if state["valid_query"]:
        return "order"

    return "end"


def order_condition(state: State):
    return state["order_status"]


def cook_condition(state: State):
    return state["cook_status"]



builder = StateGraph(State)
builder.set_entry_point("llm")

builder.add_node("llm", llm_node)
builder.add_node("order", order_node)
builder.add_node("cook", cook_node)
builder.add_node("serve", serve_node)
builder.add_node("new_query", get_new_query_node)

builder.add_edge("new_query", "llm")

builder.add_conditional_edges(
    "llm",
    llm_condition,
    {
        "order": "order",
        "end": "new_query"
    }
)

builder.add_conditional_edges(
    "order",
    order_condition,
    {
        "NA": "new_query",
        "REDUCE THE QUANTITY": "new_query",
        "SUCCESS": "cook"
    }
)

builder.add_conditional_edges(
    "cook",
    cook_condition,
    {
        "SUCCESS": "serve",
        "FAILED": "new_query"
    }
)

builder.add_edge("serve", END)

graph = builder.compile()

initial_state = {
    "user_query": query,
    "retry_count": 0
}

result = graph.invoke(initial_state)
