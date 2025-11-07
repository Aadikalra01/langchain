from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableParallel
load_dotenv()

llm= HuggingFaceEndpoint(
  repo_id="mistralai/Mistral-7B-Instruct-v0.3",
  task="text-generation"
)
llm1= HuggingFaceEndpoint(
  repo_id="meta-llama/Llama-3.1-8B-Instruct",
  task="text-generation"
)
model = ChatHuggingFace(llm=llm)
model1= ChatHuggingFace(llm=llm1)

prompt= PromptTemplate(
  template="generate short and simple notes from the following text {text}",
  input_variables=["text"]
)
prompt1= PromptTemplate(
  template="generate 5 short question from the following {text}",
  input_variables=["text"]
)
prompt2= PromptTemplate(
  template="Merge the following into a single document {notes} and {quiz} ",
  input_variables=["notes","quiz"]
)
parser= StrOutputParser()
parallel_chain= RunnableParallel({
  'notes': prompt|model|parser,
  'quiz':prompt1|model1|parser
})
merge_chain=prompt2|model1|parser
chain = parallel_chain|merge_chain
result= chain.invoke({"text":"steganography"})
print(result)


