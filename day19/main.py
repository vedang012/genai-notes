from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# Step 1. Define the state structure using TypedDict

class State(TypedDict):
    number : int


# Step 2. Create nodes

def double(state : State) -> dict:
    num = state['number']
    doubled_num = num * 2
    print(f"Doubling {num} to get {doubled_num}")
    return {'number': doubled_num}

def finish(state : State) -> dict:
    print("Final State:", state)
    return state

# Step 3. Define the decision function

def need_to_double(state : State) -> bool:
    num = state['number']
    if num < 100:
        return True
    else: 
        return False

# Step 4. Create the state graph

builder = StateGraph(State)

builder.add_node("double", double)
builder.add_node("finish", finish)

builder.add_edge(START, "double")
builder.add_conditional_edges("double", need_to_double, {True : "double", False : "finish"})

builder.add_edge("finish", END)

graph = builder.compile()

if __name__ == "__main__":
    initial_state = {"number": 1}
    graph.invoke(initial_state)