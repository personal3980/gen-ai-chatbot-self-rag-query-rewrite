"""Create an OpenAI-compatible index without changing an existing index."""
from pinecone import Pinecone, SchemaBuilder

from config import setting


def create_index():
    pc = Pinecone(api_key=setting("PINECONE_API_KEY"))
    name = "company-pdfs-openai"
    existing = pc.indexes.list()
    if name not in [index.name for index in existing]:
        schema = SchemaBuilder().add_dense_vector_field(
            "embedding", dimension=int(setting("OPENAI_EMBEDDING_DIMENSIONS", "1024")),
            metric="cosine").build()
        pc.indexes.create(name=name, schema=schema,
                          deployment={"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"})
    index = pc.describe_index(name)
    print(f"PINECONE_INDEX_NAME={name}")
    print(f"PINECONE_HOST={index.host}")


if __name__ == "__main__":
    create_index()
