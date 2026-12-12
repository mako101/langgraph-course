from langchain_core.messages import ToolMessage
from langchain_core.messages.ai import AIMessage
from typing import Literal
from langgraph.graph import START, END, StateGraph, MessagesState
from pprint import pprint

import chains as c
from tools import execute_tools


MAX_ITERATIONS = 2


def draft_node(state: MessagesState) -> dict[str, list[AIMessage]]:
    """Draft the initial response"""
    print("\nDRAFT\n")
    reponse = c.first_responder.invoke({"messages": state["messages"]})
    return {"messages": [reponse]}


def revise_node(state: MessagesState) -> dict[str, list[AIMessage]]:
    """Revise the answer based on tool results"""
    print("\nREVISE\n")
    reponse = c.revisor.invoke({"messages": state["messages"]})
    return {"messages": [reponse]}


def should_continue(state: MessagesState):
    "Determine whether to contibnue or end based on iterations count"
    print("\nSHOULD CONTINUE?\n")
    tool_call_count = sum(isinstance(item, ToolMessage) for item in state["messages"])
    if tool_call_count > MAX_ITERATIONS:
        return END
    return "tools"


graph_builder = StateGraph(MessagesState)

graph_builder.add_node('draft', draft_node)
graph_builder.add_node('revise', revise_node)
graph_builder.add_node('tools', execute_tools)

graph_builder.add_edge(START, 'draft')
graph_builder.add_edge('draft', 'tools')
graph_builder.add_edge('tools', 'revise')
graph_builder.add_conditional_edges('revise', should_continue, ['tools', END])

graph = graph_builder.compile()
graph.get_graph().draw_mermaid_png(output_file_path='graph.png')


if __name__ == "__main__":

    user_query = """As an independent London IT contractor in Dev/DevOps space,
        what are the most in-demand skills, that fetch the higest day rates on the market now?
        Focus on AI engineering (building agents, integrating LLMs into new/existing systems, but not MLOps), 
        but consider other avenues as well.
        Focus on London roles, as they should have higher rates then UK avegare.
        Provide concrete evidence for yor answer"""

    response = graph.invoke(
        {
           'messages': [
          { 'role': 'user',
            'content': user_query
            }
           ] 
        }
    )
    last_message = response["messages"][-1]

    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        pprint(last_message.tool_calls[0]["args"]["answer"])
    else:
        pprint(response)

