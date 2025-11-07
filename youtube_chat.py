from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
load_dotenv()


video_id = "6INavpFI7Eo"


transcript = ""
try:
    fetched_transcript = YouTubeTranscriptApi().fetch(video_id, languages=['en'])
    transcript_list = fetched_transcript.to_raw_data()
    transcript = " ".join(chunk["text"] for chunk in transcript_list)
    print("Transcript fetched successfully ")
except TranscriptsDisabled:
    print("No captions available for this video.")
except Exception as e:
    print(f"An error occurred: {e}")


if transcript:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([transcript])


    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(chunks, embeddings)
    print("Vector store created ")

    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

   
    question = "Is the topic of aliens discussed in this video?"
    retriever_docs = retriever.get_relevant_documents(question)
    context_text = "\n\n".join(doc.page_content for doc in retriever_docs)


    llm = HuggingFaceEndpoint(
        repo_id="mistralai/Mistral-7B-Instruct-v0.3",
        task="text-generation"
    )
    model = ChatHuggingFace(llm=llm)

    prompt = PromptTemplate(
        template=(
            "You are an assistant that answers questions based on the given context. "
            "If the context does not contain the answer, reply 'Insufficient information.'\n\n"
            "Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:"
        ),
        input_variables=["context", "question"]
    )

    final_prompt = prompt.format(context=context_text, question=question)


    result = model.invoke(final_prompt)
    print("\nAnswer:\n", result.content)

else:
    print("No transcript to process.")
