import asyncio
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from asyncio import Semaphore
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter

from app.database.vector.base import BaseVectorRepository
import logging

logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)


class PdfLoader:

    def __init__(
        self,
        vector_store: BaseVectorRepository,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        batch_size: int = 20,  # Small batches stay under Tokens-Per-Minute (TPM) caps
        max_concurrent: int = 1,  # Sequential network calls prevent burst 429s
        delay_seconds: float = 2.0,  # Paces requests to stay under Requests-Per-Minute (RPM) caps
    ):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True
        )
        self._batch_size = batch_size
        self._max_concurrent = max_concurrent
        self._delay_seconds = delay_seconds
        self._vector_store = vector_store

    async def load_document(self, file_path: str):
        loader = PyPDFLoader(file_path)
        semaphore = Semaphore(self._max_concurrent)
        batch = []
        tasks = []
        batch_count = 0

        async def worker(chunk_batch: list, batch_num: int):
            async with semaphore:
                await self._vector_store.upsert(documents=chunk_batch)
                logger.info(f"Batch {batch_num} indexed ({len(chunk_batch)} chunks)")
                await asyncio.sleep(self._delay_seconds)

        async for doc in loader.alazy_load():
            page_chunks = await asyncio.to_thread(self.splitter.split_documents, [doc])
            batch.extend(page_chunks)

            while len(batch) >= self._batch_size:
                batch_count += 1
                current_batch = batch[: self._batch_size]
                batch = batch[self._batch_size :]
                tasks.append(asyncio.create_task(worker(current_batch, batch_count)))

        if batch:
            batch_count += 1
            tasks.append(asyncio.create_task(worker(batch, batch_count)))

        await asyncio.gather(*tasks)
        logger.info("Finished indexing all pages")
