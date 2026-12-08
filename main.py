import os
import json
from pprint import pprint
from dotenv import dotenv_values, load_dotenv


from langchain_core.messages import HumanMessage
from langgraph.graph import MessagesState, StateGraph, END

from nodes import run_ageant_reasoning, tool_node

load_dotenv(override=True)



REASON = "reason"
ACT = "act"
LAST = -1



def should_continue(state: MessagesState) -> str:
    """
    if the last response (before this node) was not a tool call,
    ie if LLM reasoned that it does not need to call more tools and has the final answer
    we call the END node, ie quit the graph cycle
    otherwise continue with further actions
    """
    if not state["messages"][LAST].tool_calls:
        return END
    return ACT


flow = StateGraph(MessagesState)

# add a reasoning node
flow.add_node(REASON, run_ageant_reasoning)

# set the start of the graph
flow.set_entry_point(REASON)

# add a tool node
flow.add_node(ACT, tool_node)

# here give conditional directions to the graph
# on what to do after the started node was invoked
# depensing on what `should_continue` function returns
flow.add_conditional_edges(
    REASON, should_continue,
    {   END: END,
        ACT: ACT
    }
)

flow.add_edge(ACT, REASON)

# Compiles the `StateGraph` into a `CompiledStateGraph` object.
# The compiled graph implements the `Runnable` interface and can be invoked,
# streamed, batched, and run asynchronously.
app = flow.compile()

# Return a drawable representation of the graph => create Mermaid diagram
app.get_graph().draw_mermaid_png(output_file_path='flow.png')

if __name__ == "__main__":
    print("Hello ReAct LangGraph with Function Calling")
    res = app.invoke(
        {"messages": [HumanMessage(content="""
        What is the price of Bitcoin today?
        Convert the price from USD to GBP
        """)]})
    print(res["messages"][LAST].content)

    for message in res["messages"]:
        pprint(vars(message))
