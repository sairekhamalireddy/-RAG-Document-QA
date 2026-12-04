from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Step 1: Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Step 2: Connect to existing ChromaDB
vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)

# Step 3: Ask a question
query = input("Ask a question about Generative AI: ")

# Step 4: Search for relevant chunks
results = vectorstore.similarity_search(query, k=3)

# Step 5: Display results
print("\nRelevant information:\n")

for i, doc in enumerate(results):
    print(f"Result {i+1}:")
    print(doc.page_content)
    print("-" * 50)