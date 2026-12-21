# Restaurant Delivery LangGraph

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
