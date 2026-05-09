from langchain.chat_models import init_chat_model
from langchain.tools import tool
import os
from dotenv import load_dotenv
load_dotenv()

@tool
def get_weather(location: str) -> str:
    """get weather of location"""
    return f"The weather is sunny in {location} today"

os.environ.get("GROQ_API_KEY")

model=init_chat_model("groq:qwen/qwen3-32b")

model_with_tools=model.bind_tools([get_weather])

messages=[{"role":"user","content":"what is the weather in karachi?"}]
ai_msg=model_with_tools.invoke(messages) 
messages.append(ai_msg)


# step 2 execute tools and collect data
for tool_call in ai_msg.tool_calls:
    # execute the tool call  with generated arguments
    tool_result=get_weather.invoke(tool_call)
    messages.append(tool_result)

# step 3 pass resutls to llm as context to get final response
final_response=model_with_tools.invoke(messages)
print(final_response.text)