from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage, SystemMessage

import os
from dotenv import load_dotenv

load_dotenv()

os.environ.get("GROQ_API_KEY")

config={"configurable":{"thread_id":"1"}}

agent = create_agent(
      model="groq:meta-llama/llama-4-maverick-17b-instruct",
      checkpointer=InMemorySaver(),
      middleware=[SummarizationMiddleware(
        model="groq:llama-3.1-8b-instant",
        trigger=("messages", 10),
        keep=("messages", 4)
      )]
)

questions=[
    "what is 2+2?",
    "what is 50/20?",
    "what is 100/2?",
    "what is 1000/2?",
    "what is 200/2?",
    "what is 400/2?",
    "what is 600/2?",
    "what is 800/2?",
    "what is 1000/2?",
    "what is 2000/2?",
    "what is 4000/2?",
    "what is 6000/2?",
    "what is 8000/2?",
    "what is 10000/2?",
]

for q in questions:
    res=agent.invoke({"messages":[HumanMessage(content=q)]}, config=config)
    print(f"Messages: {res}")
    print(f"Messages length: {len(res['messages'])}")
