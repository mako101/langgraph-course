from typing import Any, Dict

from graph.chains.grader import document_grader
from graph.schema import GraphState


def grade_documents(state: GraphState) -> Dict[str, Any]:
    """
    Determines whether the retrieved documents are relevant to the question
    If any document is not relevant, we will set a flag to run web search

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Filtered out irrelevant documents and updated web_search state
    """

    print("---CHECKING DOCUMENT GRADE---")
    question = state["question"]
    documents = state["documents"]

    filtered_docs = []
    web_search = False
    for doc in documents:
        print(f"DOCUMENT:\n{doc.page_content[:120]}\n")
        grade_data = document_grader.invoke(
            {"question": question, "document": doc.page_content}
        )
        document_grade = grade_data['parsed']
        if document_grade.relevant is True:
            
            print("---GRADE: RELEVANT---\n")
            filtered_docs.append(doc)
        else:
            print("---GRADE: NOT RELEVANT---\n")
            web_search = True
            continue
    return {
        "documents": filtered_docs, 
        "question": question, 
        "web_search": web_search
        }



if __name__ == "__main__":

    from graph.nodes.retrieve import retrieve

    state = {
        'question': 'tell me about llm security'
    }
    state = retrieve(state)

    state = grade_documents(state)

    print(state)
