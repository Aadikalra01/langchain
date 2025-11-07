from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
import streamlit as st 
from langchain_core.prompts import PromptTemplate
load_dotenv()

llm= HuggingFaceEndpoint(
  repo_id="mistralai/Mistral-7B-Instruct-v0.3",
  task="text-generation"
)
model = ChatHuggingFace(llm=llm)

st.header('research tool')
paper_input = st.selectbox(
    "Select research paper name:",
    ["Attention is All You Need", "BERT: Pre-training", "GPT: Language Model"]
)

style_input = st.selectbox(
    "Select explanation style:",
    ["Beginner-friendly", "Technical", "Code-oriented", "Mathematical"]
)

length_input = st.selectbox(
    "Select explanation length:",
    ["1-2 paragraphs", "3-5 paragraphs", "Long"]
)


prompt_template = PromptTemplate(
    input_variables=["paper", "style", "length"],
    template=(
        "You are an AI research assistant who explains complex research papers clearly and accurately.\n\n"
        "Paper Title: {paper}\n"
        "Explanation Style: {style}\n"
        "Desired Length: {length}\n\n"
        "Task:\n"
        "Summarize and explain the paper '{paper}' in a {style} style.\n"
        "Keep the explanation {length} and include key insights, contributions, and examples if relevant.\n\n"
        "Make sure your response is well-structured, clear, and informative."
    )
)
user_prompt = prompt_template.format(
    paper=paper_input,
    style=style_input,
    length=length_input
)


if st.button('summarize'):
  result= model.invoke(user_prompt)
  st.write(result.content)