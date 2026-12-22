from typing import TypedDict
from langgraph.graph import END, START, StateGraph
from groq import Groq
from dotenv import load_dotenv
import os

class State(TypedDict):
    user_query: str
    query_classification: str
    action_taken: str

load_dotenv()  # Load environment variables from .env file

def user_order():
    product = "chips"
    quantity = 2
    price = 40

# llm

client = Groq(api_key = os.getenv("GROQ_API_KEY"))


# nodes

def user_query_node(state: State) -> State:
    print("Welcome to the quick commerce support assistant. Please enter your query")
    user_query = input("User: ")
    state["user_query"] = user_query
    return state

def classify_query(state: State) -> State:  
    user_query = state.get("user_query")

    prompt = f"""Classify the following user query into one of the following categories: 'failed', 'wrong', 'damaged', 'irrelevant'. User query: '{user_query}'

    failed means order is failed to deliver, wrong means user received wrong order or user received something else than his original order, damaged means user received damaged order, irrelevant means query is not related to order issues.
    """

    

    result = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a customer support assistant. Classify the user query into one of the following categories: 'failed', 'wrong', 'damaged', 'irrelevant'."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.4,
        max_tokens=60,
    )
    print(f"Query classification result: {result.choices[0].message.content}")
    state["query_classification"] = result.choices[0].message.content
    return state

def after_classification(state: State) -> str:
    classification = state.get("query_classification")

    if classification == "failed":
        return "failed"
    elif classification == "wrong":
        return "wrong"
    elif classification == "damaged":
        return "damaged"        
    else:
        print("The query is not related to order issues. Please contact our general support.")
        return "irrelevant"

def user_chooses_action(state: State) -> State:
    classification = state.get("query_classification")
    if classification == "failed" or classification == "wrong" or classification == "damaged":

        print("Please choose an action to take:")
        print("1. Issue a refund")
        print("2. Provide a replacement")

        user_option = input("Enter your choice (1-2): ")

        if user_option == "1":
            action = "refund"
            print("You have chosen to issue a refund.")
        elif user_option == "2":
            action = "replacement"
            print("You have chosen to provide a replacement.")
        else:
            print("Invalid choice. Please choose either 1 or 2.")
            return user_chooses_action(state)  # Recursively call the function until a valid choice is made
        
        state["action_taken"] = action
    else:
        print("The query is not related to order issues. Please contact our general support.")
        state["action_taken"] = "redirected to general support"
        return state


def after_action(state: State) -> str:
    action = state.get("action_taken")
    if action == "refund":
        print("The refund process has been initiated. You will receive a confirmation email shortly.")
        return "refund"
    elif action == "replacement":
        print("The replacement process has been initiated. You will receive a confirmation email shortly.")
        return "replacement"
    else:
        print("The query is not related to order issues. Please contact our general support.")
        return "redirected to general support"

def thank_you(state: State) -> State:
    print("Thank you for using our quick commerce support assistant. Have a great day!")
    return state

builder = StateGraph(State)
builder.add_node("user_query_node", user_query_node)
builder.add_node("classify_query", classify_query)
builder.add_node("user_chooses_action", user_chooses_action)
builder.add_node("thank_you", thank_you)

builder.add_edge(START, "user_query_node")
builder.add_edge("user_query_node", "classify_query")
builder.add_conditional_edges("classify_query", after_classification, {
    "failed": "user_chooses_action",
    "wrong": "user_chooses_action",
    "damaged": "user_chooses_action",
    "irrelevant": "thank_you"
})

builder.add_conditional_edges("user_chooses_action", after_action, {
    "refund": "thank_you",
    "replacement": "thank_you",
    "redirected to general support": "thank_you"
}) 

builder.add_edge("thank_you", END)
graph = builder.compile()

if __name__ == "__main__":
    graph.invoke({})