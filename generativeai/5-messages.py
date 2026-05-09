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