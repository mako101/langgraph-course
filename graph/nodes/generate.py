from typing import Any, Dict

from graph.chains.generator import generator_chain
from graph.schema import GraphState


def generate(state: GraphState) -> Dict[str, Any]:
    print("---GENERATE---")
    question = state["question"]
    documents = state["documents"]

    generation = generator_chain.invoke({"context": documents, "question": question})
    return {"documents": documents, "question": question, "generation": generation}