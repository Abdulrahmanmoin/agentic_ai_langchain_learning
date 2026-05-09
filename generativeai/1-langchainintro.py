import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# Load environment variables (including GROQ_API_KEY from .env)
load_dotenv()

os.environ.get("GROQ_API_KEY")
# model=init_chat_model("groq:llama-3.1-8b-instant")
# res=model.invoke("write me a joke on agentic AI?")
# print(res.content)

from langchain_groq import ChatGroq 

model=ChatGroq(model="qwen/qwen3-32b")

# res = model.stream("write 1000 words essay on artificial intelligence?")

# for chunk in res:
#     print(chunk.content,end="",flush=True)

res = model.batch([
    "Why do parrots talk?",
    "Why do parrots talk?"
    
], config={"max_concurrecy":5})
print(res)