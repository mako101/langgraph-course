from typing import Any, Dict
from graph.state import GraphState
from ingestion import retriever

def retrieve(state: GraphState) -> Dict[str, Any]:
    print("\n--RETRIEVE--\n")
    question =  state["question"]
    documents = retriever.invoke(question)
    return {
        "documents": documents,
        # not needed, added for clarity
        "question": question
        }