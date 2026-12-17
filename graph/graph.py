from dotenv import load_dotenv

from langgraph.graph import END, StateGraph

from graph.consts import *
from graph.nodes import generate, grade_documents, retrieve, web_search
from graph.schema import GraphState

load_dotenv()


def should_search(state):
    print("--- REVIEW DOCUMENT GRADES ---")

    if state["web_search"]:
        print(
            "---DECISION: SOME DOCUMENTS NOT RELEVANT, INCLUDING WEB SEARCH---"
        )
        return 'search'
    else:
        print("---DECISION: GENERATE---")
        return 'respond'


graph_builder = StateGraph(GraphState)

graph_builder.add_node(RETRIEVE, retrieve)
graph_builder.add_node(GRADE, grade_documents)
graph_builder.add_node(WEBSEARCH, web_search)
graph_builder.add_node(GENERATE, generate)

graph_builder.set_entry_point(RETRIEVE)

# Grade initially retrieved documents
graph_builder.add_edge(RETRIEVE, GRADE)
graph_builder.add_conditional_edges(
    GRADE,
    should_search,
    {
        'search': WEBSEARCH,
        'respond': GENERATE
    }
)

# Grade web search results
graph_builder.add_edge(WEBSEARCH, GRADE)

graph_builder.add_edge(GENERATE, END)

graph = graph_builder.compile()
graph.get_graph().draw_mermaid_png(output_file_path='graph.png')

