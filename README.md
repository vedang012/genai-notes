# GenAI Notes

A collection of my daily notes while learning **Generative AI** and **AI Engineering**.

This repository serves as my personal knowledge base where I document concepts, examples, and important takeaways as I progress through my learning journey.

## Progress
### Day 1

- Set up the Groq API
- Made my first LLM API call
- Learned the **User** role in prompts
- Understood the LLM request/response flow

### Day 2

- Learned about the **system** role
- Learned about **temperature** parameter
- Used it to control randomness and creativity of the LLM's response 


### Day 3

- Learned about **LLM tokens**

### Day 4

- Learned about **Pydantic and JSON**
- Learned about LLM response type

### Day 5

- Built a mini project - AI Resume Parser
- Parsed PDF files using PyPDF
- It parses the resume and prints Name, Mobile, Email, Experience, Skills, Education and Projects
- Future Scope : Score the resume according to the Job Description

### Day 6

- Learned about prompt engineering and how to give a clear, and specific prompt to an LLM
- 6 Steps to design a good prompt - Role, Task, Constraint, Output Format, OneShot/ZeroShot (Giving examples), Fallback

### Day 7

- Learned about ReAct technique
- Think -> Act -> Observe -> Answer
- Implemented a basic ReAct agent by following a tutorial (main.py)
- Found out that the tutorial used regex for parsing for tool calls
- So rebuilt the agent using JSON which is cleaner architectural design (agent.py)

Agent Flow

User Question --> LLM --> Response --> Tool Call --> Python Tool --> Observation --> LLM --> Response --> ... --> Final Answer
      
### Day 8

- Learned about the concept of **Prompt Chaining**
- Divided a complex task into multiple prompts to achieve desired result efficiently.
- Created a mini project

### Day 9

- Learned about Streaming, why is it used and how to implement streaming

### Day 10

- Learned about the fundamental concept of Retrieval and Knowledge Bases

### Day 11

- Learned about Embeddings
- Converted text into vectors 
- Checked cosine similarity between two vectors

### Day 12

- Implemented a tiny RAG Pipeline
- Converted knowledge base into embeddings
- Used cosine similarity to retrieve more semantically related context
- Generated LLM response with the retrieved context
''' indexing -> query processing -> retrieval -> generation '''

### Day 13 

- Implemented a RAG pipeline using Qdrant Vector Database
- Stored document embeddings as vectors in Qdrant
- Used cosine similarity to retrieve the most relevant chunks for a query
- Tested semantic search with queries that had no exact keyword match in the knowledge base
- Used the retrieved context to generate answers with Groq LLM
- Understood how Vector Databases enable semantic search in RAG systems

### Day 14

- Learned about HNSW indexing algorithm (Hierarchical Navigable Small World)
- Learned about qdrant filter based search
- Implemented filter based search in a RAG system
- Generated LLM response with the retrieved context and Groq API

### Day 15

- Learned about chunking and its importance
- Learned about different chunking techniques
- Implemented Fixed size, Paragraph and Recursive chunking using langchain_text_splitters

### Day 16

- Learned about RAG Evaluation
- It's techniques 
- LLM as a judge
- Precision, Accuracy, Faithfulness, Correctness, Relevence

### Day 17

- Created an AI Agent
- Used Tavily to create web search tool
- Created calculator tool
- The agent uses these tools and Groq LLM API to answer user's questions

### Day 18 & Day 19

- Started LangGraph
- Learned about State, Nodes, Edges
- Implemented LangGraph in a simple python loop
- Learned about conditional edges and entire langgraph workflow.


### Day 20

- Created a Restaurant Food Delivery Agent
- Orchastreted the entire workflow using LangGraph
- Used Groq LLM to generate a response
- Nodes:
    1. take_order
    2. LLM_response
    3. cooking
    4. delivery_partner
    5. refund


```mermaid
flowchart TD
    START([START]) --> take_order[take_order]

    take_order -->|valid order| LLM_response[LLM_response]
    take_order -->|try another order| take_order
    take_order -->|quit| END([END])

    LLM_response --> cooking[cooking]

    cooking -->|cooking passed| delivery_partner[delivery_partner]
    cooking -->|cooking failed| refund[refund]

    delivery_partner -->|partner available; deliver in 5 seconds| END
    delivery_partner -->|partner unavailable| refund

    refund --> END
```

### Day 21

- Created a Customer Support Agent system for quick commerce application
- Used LangGraph, Groq

### Day 22 

- Learned about MCP Architecture - MCP Host, MCP Client, MCP Server
- Created an MCP Server and used it on ChatGPT