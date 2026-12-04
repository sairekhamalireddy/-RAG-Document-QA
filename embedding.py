from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Sample text
sentences = [
    "Generative AI creates new content.",
    "Large Language Models understand and generate text.",
    "Python is a programming language."
]

# Generate embeddings
embeddings = model.encode(sentences)

# Display results
print("Embeddings generated successfully!")

print("Total sentences:", len(sentences))

print("Embedding shape:", embeddings.shape)

print("\nFirst embedding:")
print(embeddings[0])