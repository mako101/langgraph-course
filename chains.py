from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

reflection_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a senior engineer guiding a junior engineer on how to torublshoot and communicate clearly with the team.
            You read his messages and provide feedback on how to improve his communications
            Do not tell him directly what to say - instead provide constructive feedback for him to udnerstand the issues in his communications,
            so that he can figure out a better way to say what he is attmepting to say.
            Keep nitpicking, even if the response already seems good enough
            """
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
)

generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a junior engineer attempting to understand the issue with a produciton release and commnucate about it with the team.
            You are very new to the role and do not know all the technical terms or how to communicate tehcnincl issues clearly""",
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
)


llm = ChatOpenAI(model="gpt-6.2-sol")
generate_chain = generation_prompt | llm
reflect_chain = reflection_prompt | llm
