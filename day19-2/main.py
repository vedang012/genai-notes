from menu import menu

from typing import TypedDict
import os
import json

from groq import Groq
from dotenv import load_dotenv

from langgraph.graph import END, StateGraph

class State(TypedDict):
    user_query:str
    valid_query: bool
    dish:str
    quantity:int

    order_status:str
    cook_status:str
    serve_status:str

    retry_count:int
    message:str
    next_step:str
    conversation: list
    response_messages: list
    
# nodes

def extract_llm_node(state: State) -> dict:
    query = state["user_query"]

    messages = state.get("conversation", [])

    messages.append({
        "role": "user",
        "content": query
    })

    result = extract_llm(messages)

    if not result["valid"]:
        return {"valid_query": False,
                "next_step": "new_query",
                "message": "User's query is not valid",
                "conversation": messages}

    return {
            "valid_query": result["valid"],
            "dish": result["dish"],
            "quantity": result["quantity"],
            "next_step": "order",
            "message": f"""Order extracted successfully. Quantity: {result["quantity"]}, dish: {result["dish"]}""",
            "conversation":messages
        }

def response_node(state: State) -> dict:
    messages = state["response_messages"]

    messages.append({
        "role": "system",
        "content": f"""
        The restaurant operation has completed.

        Result:
        {state["message"]}

        Explain this result to the customer naturally.
        Do not invent or modify any order details.
        Ask the customer what they want to do next if necessary.

        Return a strict JSON object:

        {{
            "response": "your response to the customer"
        }}
        """
    })

    result = response_llm(messages)

    messages.append({
        "role": "assistant",
        "content": result["response"]
    })

    return {
        "response_messages": messages
    }
    


def order_node(state: State) -> dict:

    result = take_order(dish = state["dish"], quantity = state["quantity"])
    return {
                "order_status":  result["status"],
                "message": result["message"],
                "next_step": result["next_step"]
           }
    

def cook_node(state: State) -> dict:
    result = cook(dish = state["dish"], quantity = state["quantity"])
    return {
                "cook_status":  result["status"],
                "message": result["message"],
                "next_step": result["next_step"]
    }

def serve_node(state: State) -> dict:
    result = serve(dish = state["dish"], quantity = state["quantity"])
    return {
                "serve_status":  result["status"],
                "message": result["message"],
                "next_step": result["next_step"]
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
        return {
                "status": "NA",
                "message": "item not found in the menu",
                "next_step": "new_query"
            }    

    menu_item_quantity = menu_item["quantity"]

    if quantity is None:
        return {
                    "status": "NA",
                    "message": "Quantity is not mentioned by the user",
                    "next_step": "new_query"
                }


    if menu_item_quantity < quantity:
        return {
            "status": "REDUCE THE QUANTITY",
            "message": f"Only {menu_item_quantity} {dish} are available.",
            "next_step": "new_query"
        }

    menu_item["quantity"] -= quantity
    return {
        "status": "SUCCESS",
        "message": f"{quantity} {dish} ordered successfully.",
        "next_step": "cook"
    }

    

def cook(dish:str, quantity:int):
    return {
                "status": "SUCCESS",
                "message": f"{quantity} {dish} cooked successfully.",
                "next_step": "serve"
        }


def serve(dish:str, quantity:int):
    return {
                "status": "SUCCESS",
                "message": f"{quantity} {dish} served successfully.",
                "next_step": "end"
        }

# groq

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("API KEY NOT FOUND")

client = Groq(api_key = api_key)
query = str(input("ASK LLM: "))

def extract_llm(messages):

    sysprompt = f"""
    You are a restaurant waiter agent.

    Your task is to understand a customer's food order and return a JSON object with:

    - "valid": whether the query is a valid food/restaurant order
    - "dish": the exact dish name requested by the user
    - "quantity": the number of units requested

    Rules:
    - Be accurate and concise.
    - You must NEVER return a field called "response".
    - Map the user's wording to the closest matching dish in the menu.
    - Users do not need to use the exact menu item name.
    - For example, if the menu contains "masala dosa" and the user says "dosa",
      interpret it as "masala dosa".
    - Return the exact menu dish name in the "dish" field.
    - Only mark the query as invalid if you cannot reasonably determine the requested dish.
    - If the dish is unclear, set valid = False.
    - If the quantity is missing, set quantity = null.
    - If the query is invalid or unrelated, set valid = False.
    - Do NOT generate a customer-facing response.
    - Do NOT claim that an order was successfully placed.
    - Do NOT check or modify the menu quantity.
    - Do NOT make any order-related decisions.

    Example:

    {{
        "valid": true,
        "dish": "chicken burger",
        "quantity": 2
    }}

    - Always use the conversation history to understand the latest user message.

    - The latest user message may be a follow-up to the previous conversation
      and may not contain the dish name.

    - If the latest user message contains only a quantity, such as "4", use the
      previously discussed dish.

    - For example:
      Previous conversation: The customer requested masala dosa.
      Latest user message: "4"
      Interpret this as:
      {{
          "valid": true,
          "dish": "masala dosa",
          "quantity": 4
      }}


    Only use one of these dish names:

    {list(menu.keys())}
    """

    messages = [
        {
            "role": "system",
            "content": sysprompt
        },
    ] + messages

    response = client.chat.completions.create(
        model = "openai/gpt-oss-120b",
        messages = messages,
        response_format = {"type": "json_object"}
    ).choices[0].message.content

    result = json.loads(response)

    print("EXTRACT LLM RESULT:", result)


    return result

def response_llm(messages:list):
    response = client.chat.completions.create(
        model = "openai/gpt-oss-120b",
        messages = messages,
        response_format = {"type": "json_object"}
    ).choices[0].message.content

    result = json.loads(response)
    print(result["response"])
    return result



def extract_llm_condition(state: State):
    if state["valid_query"]:
        return "order"

    return "end"


def order_condition(state: State):
    return state["order_status"]


def cook_condition(state: State):
    return state["cook_status"]

def response_node_condition(state: State):
    return state["next_step"]


builder = StateGraph(State)
builder.set_entry_point("extract")

builder.add_node("extract", extract_llm_node)
builder.add_node("order", order_node)
builder.add_node("cook", cook_node)
builder.add_node("serve", serve_node)
builder.add_node("new_query", get_new_query_node)
builder.add_node("response", response_node)

builder.add_edge("new_query", "extract")

builder.add_conditional_edges(
    "extract",
    extract_llm_condition,
    {
        "order": "response",
        "end": "response"
    }
)

builder.add_conditional_edges(
    "order",
    order_condition,
    {
        "NA": "response",
        "REDUCE THE QUANTITY": "response",
        "SUCCESS": "response"
    }
)

builder.add_conditional_edges(
    "cook",
    cook_condition,
    {
        "SUCCESS": "response",
        "FAILED": "response"
    }
)

builder.add_edge("serve", "response")

builder.add_conditional_edges(
    "response",
    response_node_condition,
    {
        "order": "order",
        "new_query": "new_query",
        "cook": "cook",
        "serve": "serve",
        "end": END
    }
)


graph = builder.compile()

initial_state = {
    "user_query": query,
    "conversation": [],
    "response_messages": []
}

result = graph.invoke(initial_state)