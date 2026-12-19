"""Shared configuration and API clients. Secrets come only from the environment."""
import os
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
PDF_DIR = ROOT / "data" / "pdfs"


def setting(name, default=None):
    value = os.getenv(name, default)
    if not value:
        raise ValueError(f"Set {name} in .env (see .env.example).")
    return value


class Services:
    def __init__(self):
        self.embedding_model = setting("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        self.chat_model = setting("OPENAI_CHAT_MODEL", "gpt-6-luna")
        self.dimensions = int(setting("OPENAI_EMBEDDING_DIMENSIONS", "1024"))
        self.namespace = setting("PINECONE_NAMESPACE", "company-pdfs")
        self.embed_client = OpenAI(api_key=setting("OPENAI_EMBEDDING_API_KEY"), timeout=45, max_retries=2)
        self.chat_client = OpenAI(api_key=setting("OPENAI_CHAT_API_KEY"), timeout=60, max_retries=2)
        pc = Pinecone(api_key=setting("PINECONE_API_KEY"))
        description = pc.describe_index(setting("PINECONE_INDEX_NAME", "company-pdfs-openai")).to_dict()
        host = setting("PINECONE_HOST")
        if description["host"].removeprefix("https://").rstrip("/") != host.removeprefix("https://").rstrip("/"):
            raise ValueError("PINECONE_INDEX_NAME does not match PINECONE_HOST.")
        fields = (description.get("schema") or {}).get("fields", {})
        dense_fields = [(name, field) for name, field in fields.items() if field.get("type") == "dense_vector"]
        self.vector_field = dense_fields[0][0] if dense_fields else None
        if fields and not dense_fields:
            raise ValueError(
                "This Pinecone index uses integrated embeddings (currently llama-text-embed-v2), "
                "not caller-supplied OpenAI vectors. Use a separate index with a dense_vector "
                "field named embedding, dimension 1024, cosine metric. Then update "
                "PINECONE_INDEX_NAME and PINECONE_HOST in .env. The existing index was not changed.")
        dimension = dense_fields[0][1].get("dimension") if dense_fields else description.get("dimension")
        if dimension != self.dimensions:
            raise ValueError(f"Index dimension is {dimension}; expected {self.dimensions}.")
        self.index = pc.index(host=host)

    def upsert(self, records):
        if self.vector_field:
            documents = [{"_id": record["id"], self.vector_field: record["values"],
                          **record["metadata"]} for record in records]
            self.index.documents.upsert(namespace=self.namespace, documents=documents)
        else:
            self.index.upsert(vectors=records, namespace=self.namespace)

    def search(self, vector, top_k, filters):
        if self.vector_field:
            response = self.index.documents.search(
                namespace=self.namespace, top_k=top_k, filter=filters,
                score_by=[{"type": "dense_vector", "fields": [self.vector_field], "values": vector}],
                include_fields=["parent_id", "parent_text", "source", "page"])
            return [SimpleNamespace(metadata={key: value for key, value in match.to_dict().items() if not key.startswith("_")}, score=match.score) for match in response.matches]
        return self.index.query(namespace=self.namespace, vector=vector, top_k=top_k,
                                filter=filters, include_metadata=True).matches

    def embed(self, texts):
        response = self.embed_client.embeddings.create(
            model=self.embedding_model, dimensions=self.dimensions, input=texts)
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]

    def structured(self, instruction, payload, schema):
        # Luna accepts temperature only with reasoning disabled.
        options = {"reasoning_effort": "none"} if self.chat_model == "gpt-6-luna" else {}
        result = self.chat_client.chat.completions.parse(
            model=self.chat_model, temperature=0, **options,
            messages=[{"role": "system", "content": instruction},
                      {"role": "user", "content": payload}], response_format=schema)
        parsed = result.choices[0].message.parsed
        if parsed is None:
            raise ValueError("The model declined or returned an incomplete response.")
        return parsed
