import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langchain.tools import tool
from langchain.agents import create_agent


load_dotenv()

os.environ.get("TAVILY_API_KEY")
os.environ.get("GROQ_API_KEY")

model=ChatGroq(model="qwen/qwen3-32b")

tavily_search_tool = TavilySearch(
    max_results=5,
    topic="general",
)

@tool("calculator", description="evaluate any mathematical expression")
def calc(expression:str):
    """evaluate any mathematical expression"""
    return eval(expression)

agent = create_agent(
    model=model,
    tools=[tavily_search_tool, calc],
)

user_input="What is current AI news for Anthropic? And then calculate 5+5?."
# for msg in agent.stream(
#     {"messages": user_input},
#     stream_mode="values",
#     ):
#       print(msg["messages"][-1].pretty_print())

agent.invoke({"messages": user_input})