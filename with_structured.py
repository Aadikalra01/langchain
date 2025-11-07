from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
load_dotenv()
from typing import TypedDict

llm= HuggingFaceEndpoint(
  repo_id="mistralai/Mistral-7B-Instruct-v0.3",
  task="text-generation"
)
class Review(TypedDict):
      summary:str
      sentiment:str

model= ChatHuggingFace(llm = llm)

structured_model= model.with_structured_output(Review)

result=structured_model.invoke("the hardware is great,but the software feels bloated.there are too many pre-installed apps that i cant remove.Also the ui looks outdated compared to other brands")

print(result)