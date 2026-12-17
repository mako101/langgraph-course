from typing import Any, Dict
from graph.schema import GraphState, RetrieveOutput
from ingestion import retriever


# langchain_core.documents.base.Document

def retrieve(state: GraphState) -> RetrieveOutput:
    print("\n--RETRIEVE--\n")
    question = state["question"]
    # documents = retriever.invoke(question)

    # TEST
    documents = retriever.invoke("what is foobar?")

    return {
        "documents": documents,
        # not needed, added for clarity
        "question": question
        }


if __name__ == "__main__":

    state = {
        'question': 'tell me about llm security'
    }
    result = retrieve(state)
    for doc in result['documents']:
        print(type(doc))
