import os
import streamlit as st
from dotenv import load_dotenv
from google import genai
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

st.set_page_config(
    page_title="RAG Document Q&A",
    page_icon="🤖",
    layout="centered"
)

st.title("RAG Document Q&A")
st.subheader("Your AI-powered PDF Assistant")
st.write("Ask questions about your Generative AI study guide.")

if not api_key:
    st.error("Gemini API key not found. Check your .env file.")
    st.stop()

client = genai.Client(api_key=api_key)


@st.cache_resource
def load_resources():

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma(
        persist_directory="chroma_db",
        embedding_function=embedding_model
    )

    return vectorstore


vectorstore = load_resources()

if "messages" not in st.session_state:
    st.session_state.messages = []


if st.button("Clear Chat"):
    st.session_state.messages = []
    st.rerun()


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


question = st.chat_input("Ask a question about your PDF...")


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Searching your document..."):

            try:

                results = vectorstore.similarity_search(
                    question,
                    k=3
                )

                context = "\n\n".join(
                    [doc.page_content for doc in results]
                )

                prompt = f"""
                Answer the question using only the context below.

                If the answer is not available in the context,
                say that the information is not available
                in the document.

                Context:
                {context}

                Question:
                {question}
                """

                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt
                )

                answer = response.text

                st.markdown(answer)

                st.markdown("### Sources")

                source_pages = sorted(set(
                    doc.metadata.get("page", 0) + 1
                    for doc in results
                ))

                for page in source_pages:
                    st.write("PDF Page:", page)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:
                st.error("Error: " + str(e))