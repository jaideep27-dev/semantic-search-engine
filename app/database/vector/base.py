from abc import ABC, abstractmethod
from typing import Any, Optional
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

class BaseVectorRepository(ABC):
    @abstractmethod
    async def upsert(
        self,
        documents: list[Document],
        ids: Optional[list[str]] = None,
        namespace: Optional[str] = None
    ) -> list[str]:
        ...

    @abstractmethod
    async def search(
        self,
        query: str,
        k: int = 4,
        filters: Optional[dict[str, Any]] = None,
        namespace: Optional[str] = None
    ) -> list[tuple[Document, float]]:
        ...

    @abstractmethod
    async def delete(
        self,
        ids: Optional[list[str]] = None,
        filters: Optional[dict[str, Any]] = None,
        namespace: Optional[str] = None
    ) -> None:
        ...

    @abstractmethod
    def as_retriever(
        self,
        k: int = 4,
        filters: Optional[dict[str, Any]] = None,
        namespace: Optional[str] = None
    ) -> BaseRetriever:
        ...

    @abstractmethod
    async def close(self) -> None:
        ...

    @abstractmethod
    async def is_empty(self) -> bool:
        ...
