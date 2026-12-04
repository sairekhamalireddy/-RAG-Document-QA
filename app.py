import os
from dotenv import load_dotenv
from google import genai
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Step 1: Load API key
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

# Step 2: Connect to Gemini
client = genai.Client(api_key=api_key)

# Step 3: Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Step 4: Connect to ChromaDB
vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)

# Step 5: Start chatbot
print("\nWelcome to RAG Document Q&A!")
print("Ask questions about your PDF.")
print("Type 'exit' to stop.")

while True:

    question = input("\nYour question: ")

    if question.lower() == "exit":
        print("Thank you for using RAG Document Q&A!")
        break

    # Step 6: Retrieve relevant information
    results = vectorstore.similarity_search(
        question,
        k=3
    )

    context = "\n\n".join(
        [doc.page_content for doc in results]
    )

    # Step 7: Create prompt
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

    # Step 8: Generate answer using Gemini
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        print("\nAnswer:")
        print(response.text)

    except Exception as e:
        print("\nError generating answer:", e)