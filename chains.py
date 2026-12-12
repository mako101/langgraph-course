import datetime
from dotenv import load_dotenv
from pprint import pprint

from langchain_core.output_parsers.openai_tools import (
    JsonOutputToolsParser,
    PydanticToolsParser
)

from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from schemas import AnswerQuestion, ReviseAnswer

load_dotenv()

llm = ChatOpenAI(model='gpt-6.2-sol')
json_parser = JsonOutputToolsParser(return_id=True)
pydantic_parser = PydanticToolsParser(tools=[AnswerQuestion])


actor_prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are expert researcher.
Current date: {today}

1. {initial_instructions}
2. Reflect and critique your answer. Be severe to maximize improvement.
3. Recommend search queries to research information and improve your answer.""",
        ),
        MessagesPlaceholder(variable_name="messages"),
        ("system", "Answer the user's question above using the required format."),
    ]
# pre-fills one or more inputs of the prompt with the set values
).partial(
    today=lambda: datetime.date.today(),
)

first_responder_prompt_template = actor_prompt_template.partial(
    initial_instructions='provide a detailed 200-300 word answer'
)

first_responder = first_responder_prompt_template | llm.bind_tools(
    tools=[AnswerQuestion],
    # force the LLM to use a specific tool,
    # instead of letting it choose freely
    tool_choice="AnswerQuestion"
    )

revise_instructions = """
Revise your previous answer using the new information.
    - You should use the previous critique to add important information to your answer.
    - You should use the previous critique to remove superfluous information from your answer and make SURE it is does not exceed the stated wored limit.
        - Target specific job listing sites below:
            - LinkedIn, TotalJobs, JobServe, Reed
        - Include direct links to sample relevant jobs from  multiple job sites, up to 5
        - Ensure the job postings are current as of today
"""

revisor = actor_prompt_template.partial(
    initial_instructions=revise_instructions
) | llm.bind_tools(tools=[ReviseAnswer], tool_choice="ReviseAnswer")

if __name__ == "__main__":
    human_message = HumanMessage(
        content="""As an independent UK IT contractor in Dev/DevOps space,
        what are the most in-demand skills, that fetch the higest day rates on the market now?
        Provide concrete evidence for yor answer""")

    chain = first_responder_prompt_template | llm.bind_tools(
    tools=[AnswerQuestion],
    # force the LLM to use a specific tool,
    # instead of letting it choose freely
    tool_choice="AnswerQuestion"
    ) | pydantic_parser

    response = chain.invoke(input={"messages": [human_message]})
    pprint(response)