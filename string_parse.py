from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate 
from langchain_core.output_parsers import StrOutputParser
load_dotenv()

llm = HuggingFaceEndpoint(
   repo_id="mistralai/Mistral-7B-Instruct-v0.3",
   task="text-generation"
)
template1=PromptTemplate(
  template='write a detailed report on{topic}',
  input_variable=['topic']
)
template2=PromptTemplate(
  template='write a 2 line summary on the following  on {text}',
  input_variable=['topic']
)

model= ChatHuggingFace(llm=llm)
parser= StrOutputParser()
chain = template1 | model| parser|template2|model|parser
result= chain.invoke('topic:''virat kohli')
print(result)