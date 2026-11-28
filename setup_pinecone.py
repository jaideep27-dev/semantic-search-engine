from pinecone import Pinecone, ServerlessSpec

pc = Pinecone(api_key="")

pc.create_index(
    name="semantic-search-engine",
    dimension=1024,  # Change to match your LangChain `embeddings` model dimension
    metric="cosine",
    spec=ServerlessSpec(
        cloud="aws",
        region="us-east-1",
    ),
)

# Print your new index host URL for .env
desc = pc.describe_index("semantic-search-engine")
print("INDEX_HOST:", desc.host)
