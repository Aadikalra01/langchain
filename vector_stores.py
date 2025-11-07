from langchain.vectorstores import Chroma
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()


llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.3",
    task="text-generation"
)
model = ChatHuggingFace(llm=llm)


doc1 = Document(
    page_content="Transformers have revolutionized natural language processing by enabling models like BERT and GPT.",
    metadata={"title": "Attention Is All You Need", "page": 1, "author": "Vaswani et al.", "year": 2017}
)

doc2 = Document(
    page_content="Reinforcement learning has been widely applied to game playing and robotics with remarkable success.",
    metadata={"title": "Deep Reinforcement Learning Overview", "page": 2, "author": "Mnih et al.", "year": 2015}
)

docs = [doc1, doc2]

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


vector_st = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory='chroma_db',
    collection_name='sample'
)

print(" Vector store created successfully:", vector_st)
