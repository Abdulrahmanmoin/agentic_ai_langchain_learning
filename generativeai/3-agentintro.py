from langchain.agents import create_agent
from langchain.tools import tool
import os
from dotenv import load_dotenv
load_dotenv()

@tool
def get_weather(location: str) -> str:
    """get weather of location"""
    return f"The weather is sunny in {location} today"

os.environ.get("GROQ_API_KEY")

agent=create_agent(
    model="groq:meta-llama/llama-4-maverick-17b-instruct",
    tools=[get_weather],
    system_prompt="You are a helpful assistant"
)

print(agent)

res=agent.invoke({"messages": [{"role":"user","content":"what is the weather in karachi?"}]})
print(res["messages"][-1].content)