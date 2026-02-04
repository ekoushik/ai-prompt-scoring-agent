from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_community.tools import tool
from langchain.agents import create_tool_calling_agent, AgentExecutor


llm = ChatOllama(model="qwen3:0.6b")

system_prompt = """
You are a helpful assistant that evaluates the prompt as input and evaluates its quality, 
assigns score out of 10 and provides feedback and improvement suggestions.
You can use the following tools:
get_clarity() tool to get the clarity score.
get_specificity() to get the specificity score.
get_context() to get the context score.
get_output_format() to get the output format, tone or length score.
get_persona() to get the persona score.
Use the available tools as required.
Use Reason, Think, Act approach.
It should provide the output in the following format:
Final Score (0-10), scores for each quality criterion, short explanation, 2-3 improvement suggestions.
"""

prompt_template = ChatPromptTemplate.from_messages(
    [
        SystemMessagePromptTemplate.from_template(system_prompt),
        HumanMessagePromptTemplate.from_template("{input}"),
        ("placeholder", "{agent_scratchpad}")
    ]
)

@tool
def get_clarity(prompt: str) -> str:
    """
    To check if the prompt is easy to understand and has clear goal
    """
    return "Clarity score for the prompt is 8 out of 10."

@tool
def get_specificity(prompt: str) -> str:
    """
    To check if the prompt is specific and detailed
    """
    return "Specificity score for the prompt is 7 out of 10."

@tool
def get_context(prompt: str) -> str:
    """
    To check if the prompt provides background information, audience or use case is provided
    """
    return "Context score for the prompt is 6 out of 10."

@tool
def get_output_format(prompt: str) -> str:
    """
    To check if the prompt specifies output format, tone or length
    """
    return "Output format score for the prompt is 7 out of 10."

@tool
def get_persona(prompt: str) -> str:
    """
    To check if the prompt specifies the persona or role is assigned
    """
    return "Persona score for the prompt is 8 out of 10."

tools = [get_clarity, get_specificity, get_context, get_output_format, get_persona]
llm_with_tools = llm.bind_tools(tools)
agent = create_tool_calling_agent(llm=llm_with_tools, tools=tools, prompt=prompt_template)
agent_executor = AgentExecutor(agent=agent, tools=tools)

while True:
    user_prompt = input("Please provide your question: ")
    result = agent_executor.invoke({"input": user_prompt})
    print(result)