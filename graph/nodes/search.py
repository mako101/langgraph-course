from typing import Any, Dict

from langchain_core.documents import Document
from langchain_tavily import TavilySearch

from graph.schema import GraphState
from dotenv import load_dotenv

load_dotenv()
web_search_tool = TavilySearch(max_results=3)


def web_search(state: GraphState) -> Dict[str, Any]:
    print("\n---WEB SEARCH---\n")
    question = state["question"]
    # "documents" is not populated yet if the router sent us straight to web search
    documents = state["documents"] if "documents" in state else None

    tavily_results = web_search_tool.invoke({"query": question})["results"]

    # #TEST
    # tavily_results = web_search_tool.invoke({"query": "what is foobar"})["results"]

    # produce a single large document from multiple query results
    for tavily_result in tavily_results:
        print(f"WEB RESULT:\n{tavily_result["content"][:120]}\n")
    joined_tavily_result = "\n\n".join(
        [tavily_result["content"] for tavily_result in tavily_results]
    )
    web_results = Document(page_content=joined_tavily_result)
    if documents is not None:
        documents.append(web_results)
    else:
        documents = [web_results]
    return {"documents": documents, "question": question}


if __name__ == "__main__":
    results = web_search(state={"question": "agent security vulnerabilities", "documents": None})
    print(results["documents"][-1].page_content)