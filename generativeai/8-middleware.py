from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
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
      model="groq:qwen/qwen3-32b",
      checkpointer=InMemorySaver(),
      middleware=[SummarizationMiddleware(
        model="groq:meta-llama/llama-4-maverick-17b-instruct",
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



# HITL

# @tool
def read_email(email_id:str):
    """Read the gmail"""
    return f"""
          email id: {email_id}
          subject: "Regarding project" 
          sender: "John"
          body: "This is the body of the email"
    """

# @tool()
def send_email(to:str, subject:str, body:str):
    """Send the email"""
    return f"Email sent to {to}"

config={"configurable":{"thread_id":"2"}}

agent = create_agent(
      model="groq:qwen/qwen3-32b",
      tools=[read_email, send_email],
      checkpointer=InMemorySaver(),
      middleware=[HumanInTheLoopMiddleware(
        interrupt_on={
          "send_email": {
            "allowed_decision": ["accept", "edit", "reject"]
          },
          "read_email": False
        }
      )],
)

config = {"configurable": {"thread_id": "2"}}

res = agent.invoke(
    {"messages": [HumanMessage(content="Send email to john@test.com with subject 'Hello' and body 'How are you?'" )]},
    config=config,
)
print(res)


from langgraph.types import Command

## step 1: approve

if "__interrupt__" in res:
    print("Approving")

    res = agent.invoke(
      Command(
        resume={
          "decisions": [
            {"type": "approve"}
          ]
        }
      )
    )

    print(f"Result: {res['messages'][-1].content}")