
import ollama

# Models
language_model = "llama3.2:3b"
embedding_model = "nomic-embed-text"

# Load personal information
with open("data/about_me.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Split text into chunks
chunks = [
    text[i:i + 500]
    for i in range(0, len(text), 500)
]

# Temporary vector database
VECTOR_DB = []


# Generate and store embeddings
def add_chunk_to_vector_db(chunk):
    embedding = ollama.embed(
        model=embedding_model,
        input=chunk
    )["embeddings"][0]

    VECTOR_DB.append((chunk, embedding))


for chunk in chunks:
    add_chunk_to_vector_db(chunk)


# Calculate cosine similarity
def cosine_similarity(vec1, vec2):

    dot_product = sum(a * b for a, b in zip(vec1, vec2))

    norm1 = sum(a * a for a in vec1) ** 0.5
    norm2 = sum(b * b for b in vec2) ** 0.5

    if norm1 == 0 or norm2 == 0:
        return 0

    return dot_product / (norm1 * norm2)


# Retrieve relevant chunks
def retriever(query, top_k=3):

    query_embedding = ollama.embed(
        model=embedding_model,
        input=query
    )["embeddings"][0]

    similarities = []

    for chunk, embedding in VECTOR_DB:

        similarity = cosine_similarity(
            query_embedding,
            embedding
        )

        similarities.append((chunk, similarity))

    similarities.sort(
        key=lambda x: x[1],
        reverse=True
    )

    return [chunk for chunk, score in similarities[:top_k]]


# Chatbot
print("Personal AI Assistant")
print("Type 'exit' to stop.\n")

while True:

    query = input("You: ")

    if query.lower() == "exit":
        print("Goodbye!")
        break

    # Retrieve relevant information
    results = retriever(query)

    context = "\n".join(results)

    instruction_prompt = """
    You are my personal AI assistant.

    Answer questions using only the provided context.
    If the information is not available, say you don't know.
    Do not make up personal information.
    """

    # Generate response
    stream = ollama.chat(
        model=language_model,
        messages=[
            {
                "role": "system",
                "content": instruction_prompt
            },
            {
                "role": "user",
                "content": f"""
                Context:
                {context}

                Question:
                {query}
                """
            }
        ],
        stream=True
    )

    print("\nAI: ", end="")

    for chunk in stream:
        print(
            chunk["message"]["content"],
            end="",
            flush=True
        )

    print("\n")
