from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

import os
from dotenv import load_dotenv

load_dotenv()

os.environ.get("GROQ_API_KEY")

config={"configurable":{"thread_id":"1"}}

agent = create_agent(
      model="groq:qwen/qwen3-32b",
      checkpointer=InMemorySaver()
)

agent.invoke({"messages":[HumanMessage(content="Hey, my name is Abdul Rahman Moin?")]}, config=config)
print(agent.invoke({"messages":[HumanMessage(content="What is my name?")]}, config=config))