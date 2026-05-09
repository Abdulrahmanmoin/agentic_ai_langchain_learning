import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field

load_dotenv()

os.environ.get("GROQ_API_KEY")
model=init_chat_model("groq:qwen/qwen3-32b")


# class Movie(BaseModel):
#     title:str=Field(description="title of the movie")
#     year:int=Field(description="year of the movie")
#     director:str=Field(description="director of the movie")
#     rating:float=Field(description="rating of the movie")

# model_with_structure=model.with_structured_output(Movie, include_raw=True) 
# print(model_with_structure.invoke("Provide the details about movie Inception"))

# class Actor(BaseModel):
#     name:str=Field(description="name of the actor")
#     role:str=Field(description="role of the actor")

# class Movie(BaseModel):
#     title:str
#     year:int
#     cast:list[Actor]
#     genres:list[str]
#     budget:str=Field(description="budget in million USD.")

# model_with_structure=model.with_structured_output(Movie)
# print(model_with_structure.invoke("Provide the details about movie Inception"))

# ==================================   TYPEDICT APPROACH ================================

from typing_extensions import TypedDict, Annotated

# class Actor(TypedDict):
#     name:str
#     role:str

# class MovieDict(TypedDict):
#     title: Annotated[str, ..., "title of the movie"]
#     year: Annotated[int, ..., "year of the movie"]
#     director: Annotated[str, ..., "director of the movie"]
#     rating: Annotated[float, ..., "rating of the movie"]

# model_with_structure=model.with_structured_output(MovieDict)
# print(model_with_structure.invoke("Provide the details about avengers Inception"))

# class ActorDict(TypedDict):
#     name: Annotated[str, ..., "name of the actor"]
#     role: Annotated[str, ..., "role of the actor"]

# class MovieNestedDict(TypedDict):
#     title: str
#     year: int
#     cast: list[ActorDict]
#     genres: list[str]
#     budget: Annotated[str, ..., "budget in million USD."]

# model_with_structure = model.with_structured_output(MovieNestedDict)
# print(model_with_structure.invoke("Provide the details about movie The Avengers"))

# =========================== Dataclass APPROACH with CREATE AGENT ================================

from dataclasses import dataclass
from langchain.agents import create_agent

@dataclass
class ContactInfo:
    name:str
    email:str
    phone:str

agent=create_agent(
    model="qwen/qwen3-32b",
    response_format=ContactInfo
)

response=agent.invoke({"input":"Extract the contact info from this text - Name:John Doe, Email: [EMAIL_ADDRESS], Phone:1234567890"})
print(response["structured_response"])
