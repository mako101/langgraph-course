from typing import List, TypedDict
from langchain_core.documents.base import Document


class RetrieveOutput(TypedDict):
    """Document retriever output scjema"""
    documents: list[Document]
    question: str


class GraphState(TypedDict):
    """
    Represents the state of our graph.

    Attributes:
        question: question
        generation: LLM generation
        web_search: whether to add search
        documents: list of documents
    """

    question: str
    generation: str
    web_search: bool
    documents: List[Document]