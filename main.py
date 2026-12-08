from openai.types.beta.beta_response_input_item import MessageAgent
from typing import TypedDict, Annotated

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from chains import generate_chain, reflect_chain


class MessageGraph(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


REFLECT = "reflect"
GENERATE = "generate"


def generation_node(state: MessageGraph):
    return {"messages": [generate_chain.invoke({"messages": state["messages"]})]}


def reflection_node(state: MessageGraph):
    res = reflect_chain.invoke({"messages": state["messages"]})
    return {"messages": [HumanMessage(content=res.content)]}


builder = StateGraph(state_schema=MessageGraph)
builder.add_node(GENERATE, generation_node)
builder.add_node(REFLECT, reflection_node)
builder.set_entry_point(GENERATE)


def should_continue(state: MessageGraph):
    if len(state["messages"]) > 6:
        return END
    return REFLECT


builder.add_conditional_edges(
    GENERATE, should_continue,
    # while graph works without explicitly specifying the path_map,
    # it cannot correctly infer the possible edges before running, 
    # so the generated diagram is inaccurate
    {REFLECT:REFLECT, END: END})
builder.add_edge(REFLECT, GENERATE)

graph = builder.compile()
print(graph.get_graph().draw_mermaid())
graph.get_graph().print_ascii()
graph.get_graph().draw_mermaid_png(output_file_path='flow.png')

if __name__ == "__main__":
    print("Hello LangGraph")
    inputs = {
        "messages": [
            HumanMessage(
                content="""
                hey, can you clean this up so i can post it in the engineering channel?

                the deploy thing is broken again. staging passed but prod failed. maybe
                permissions? sam rolled it back around 2 i think. customers were getting
                errors for a bit, dunno how many. someone should check the logs before
                we try again.
                """
            )
        ]
    }
    response = graph.invoke(inputs)
    # print(response)
    for count, message in enumerate(response['messages']):
        print(f"Message {count + 1}:\n")
        print(message.content)
        print("\n\n")
