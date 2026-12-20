from enum import StrEnum

RETRIEVE = "retrieve"
GRADE = "grade_documents"
GENERATE = "generate"
WEBSEARCH = "websearch"


class DataSource(StrEnum):
    WEBSEARCH = WEBSEARCH
    RETRIEVE = RETRIEVE