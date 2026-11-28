from typing import Any, Optional
from pinecone import Pinecone, PineconeAsyncio
from langchain_pinecone import PineconeVectorStore
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from app.database.vector.base import BaseVectorRepository


class AsyncPineconeRepository(BaseVectorRepository):
    def __init__(
        self,
        index_host: str,
        api_key: str,
        embeddings: Embeddings,
        default_namespace: str = "",
    ):
        self._index_host = index_host
        self._namespace = default_namespace
        self.__api_key=api_key
        self._store = PineconeVectorStore(
            host=self._index_host,
            namespace=self._namespace,
            embedding=embeddings,
            pinecone_api_key=self.__api_key,
        )

    def _resolve_namespace(self, namespace: Optional[str]) -> str:
        return namespace if namespace is not None else self._namespace

    async def upsert(
        self,
        documents: list[Document],
        ids: Optional[list[str]] = None,
        namespace: Optional[str] = None,
    ) -> list[str]:
        return await self._store.aadd_documents(
            documents=documents, ids=ids, namespace=self._resolve_namespace(namespace)
        )

    async def search(
        self,
        query: str,
        k: int = 4,
        filters: Optional[dict[str, Any]] = None,
        namespace: Optional[str] = None,
    ) -> list[tuple[Document, float]]:
        return await self._store.asimilarity_search_with_score(
            query=query,
            k=k,
            filter=filters,
            namespace=self._resolve_namespace(namespace),
        )

    async def delete(
        self,
        ids: Optional[list[str]] = None,
        filters: Optional[dict[str, Any]] = None,
        namespace: Optional[str] = None,
    ) -> None:
        await self._store.adelete(
            ids=ids, filter=filters, namespace=self._resolve_namespace(namespace)
        )

    def as_retriever(
        self,
        k: int = 4,
        filters: Optional[dict[str, Any]] = None,
        namespace: Optional[str] = None,
    ) -> BaseRetriever:
        search_kwargs: dict[str, Any] = {
            "k": k,
            "namespace": self._resolve_namespace(namespace),
        }
        if filters:
            search_kwargs["filter"] = filters
        return self._store.as_retriever(search_kwargs=search_kwargs)

    async def is_empty(self) -> bool:
        async with PineconeAsyncio(api_key=self.__api_key) as pc:
            async with pc.IndexAsyncio(host=self._index_host) as idx:
                stats = await idx.describe_index_stats()
                return stats.total_vector_count == 0

    async def close(self) -> None:
        await self._store.aclose()
