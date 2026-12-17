from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, StrictBool
from langchain_openai import ChatOpenAI

from dotenv import load_dotenv
load_dotenv()

class DocumentGrade(BaseModel):
    """Boolean result for the relevance check of retrived documents"""
    relevant: StrictBool

llm = ChatOpenAI(model="gpt-6.2-sol")

structured_llm_grader = llm.with_structured_output(
    schema=DocumentGrade,

    # note including the raw data CHANGES the output structure:
    # {
    # "raw": AIMessage(...),          # the model message, before parsing
    # "parsed": DocumentGrade(...),   # the graded result, or None if parsing failed
    # "parsing_error": None,          # or the exception
    # }
    include_raw=True)

system = """You are a grader assessing relevance of a retrieved document to a user question. \n 
    If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant. \n
    Give a boolean `True` or `False` score to indicate whether the document is relevant to the question."""


grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
    ]
)

document_grader = grade_prompt | structured_llm_grader