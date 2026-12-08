from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode

from react import llm, tools

load_dotenv()


SYSTEM_MESSAGE = """You are a helpful agent that can use tools to answer questions"""


# reasoning node
# every langgraph node should accept and return state objects
def run_ageant_reasoning(state: MessagesState) -> MessagesState:
    """Run the agent reasoning node"""
    response = llm.invoke(
        [SystemMessage(content=SYSTEM_MESSAGE), *state["messages"]]
    )
    return {'messages': [response]}

tool_node = ToolNode(tools)
