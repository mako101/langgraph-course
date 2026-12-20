from graph.schema import GraphState
from graph.chains.router import RouteQuery, question_router
import graph.consts as c


def route_question(state: GraphState):
        print("\n--ROUTING QUESTION--\n")
        question = state["question"]
        source: RouteQuery = question_router.invoke(
            {"question": question}
        )
        if source.datasource == c.RETRIEVE:
            print("\n--ROUTED TO VECTOR DB--\n")
            return c.RETRIEVE
        elif source.datasource == c.WEBSEARCH:
            print("\n--ROUTED TO WEB SEARCH--\n")
            return c.WEBSEARCH
        else:
            raise ValueError(source.datasource)


if __name__ ==  "__main__":

    # state = {"question": "what is prompt engineering?"}
    state = {"question": "what is the meaning of lyf?"}

    result = route_question(state)

    print(result)