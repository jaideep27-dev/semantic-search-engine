from typing import Annotated

from fastapi import Depends, Request
from langchain.embeddings import Embeddings
from langchain.chat_models import BaseChatModel

from app.database.vector.base import BaseVectorRepository
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama, OllamaEmbeddings
from app.service.document_service import PdfLoader
from app.core.config import embedding_settings, llm_settings
from functools import lru_cache

from app.service.search_service import SearchService


@lru_cache(maxsize=1)
def get_llm() -> BaseChatModel:
    if llm_settings.LLM_PROVIDER == "gemini":
        return ChatGoogleGenerativeAI(
            model=llm_settings.LLM_MODEL, api_key=llm_settings.LLM_API_KEY.get_secret_value()
        )
    return ChatOllama(model=llm_settings.LLM_MODEL, reasoning=False)


ChatModelDep = Annotated[BaseChatModel, Depends(get_llm)]


@lru_cache(maxsize=1)
def get_embedding_model() -> Embeddings:
    if embedding_settings.EMBEDDING_MODEL_PROVIDER == "gemini":
        return GoogleGenerativeAIEmbeddings(
            model=embedding_settings.EMBEDDING_MODEL,
            output_dimensionality=embedding_settings.OUTPUT_DIMENSIONALITY,
            api_key=embedding_settings.LLM_API_KEY.get_secret_value(),
        )
    else:
        return OllamaEmbeddings(
            model=embedding_settings.EMBEDDING_MODEL,
            dimensions=embedding_settings.OUTPUT_DIMENSIONALITY,
        )


def get_vector_store(request: Request) -> BaseVectorRepository:
    return request.app.state.vector_db


VectorRepositoryDep = Annotated[BaseVectorRepository, Depends(get_vector_store)]


def get_pdf_loader(vectore_repository: VectorRepositoryDep) -> PdfLoader:
    return PdfLoader(
        chunk_size=embedding_settings.CHUNK_SIZE,
        chunk_overlap=embedding_settings.CHUNK_OVERLAP,
        max_concurrent=embedding_settings.MAX_CONCURRENT_EMBEDDING_MODEL_REQUESTS,
        delay_seconds=embedding_settings.DELAY_BETWEEN_REQUESTS,
        batch_size=embedding_settings.BATCH_SIZE,
        vector_store=vectore_repository,
    )


PdfLoaderDep = Annotated[PdfLoader, Depends(get_pdf_loader)]


def get_search_service(
    vector_store: VectorRepositoryDep, llm: ChatModelDep
) -> SearchService:
    return SearchService(vector_store=vector_store, llm=llm)


SearchServiceDep = Annotated[SearchService, Depends(get_search_service)]
