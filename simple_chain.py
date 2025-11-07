from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
load_dotenv()

llm= HuggingFaceEndpoint(
  repo_id="mistralai/Mistral-7B-Instruct-v0.3",
  task="text-generation"
)
model = ChatHuggingFace(llm=llm)
parser=StrOutputParser()

prompt = PromptTemplate(
  template= 'generate 5 fact about {topic}',
  input= ['topic']
)

chain= prompt|model|parser
result=chain.invoke({'topic':'dsa'})
print(result)