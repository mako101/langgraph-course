from dotenv import load_dotenv

load_dotenv()

import schemas as s
from langchain_tavily import TavilySearch
from langchain_core.tools import StructuredTool
from langgraph.prebuilt import ToolNode


search_tool = TavilySearch(max_results=5)

def run_queries(search_queries: list[str], **kwargs):
    """Run genreated queries as a batch"""
    print("\nTOOLS: QUERY\n")
    return search_tool.batch([{"query": query} for query in search_queries])

execute_tools = ToolNode([
    StructuredTool.from_function(run_queries, name=s.AnswerQuestion.__name__),
    StructuredTool.from_function(run_queries, name=s.ReviseAnswer.__name__)
])
