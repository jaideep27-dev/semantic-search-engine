from fastapi import FastAPI
from contextlib import asynccontextmanager
from app.database.vector.pinecone import AsyncPineconeRepository
from app.service.document_service import PdfLoader
from app.core.config import vector_store_settings
from app.api.dependencies import get_embedding_model, get_pdf_loader
from app.api.v1.router import routers
import logging

logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):

    vector_db = AsyncPineconeRepository(
        index_host=vector_store_settings.INDEX_HOST,
        api_key=vector_store_settings.VECTOR_STORE_API_KEY.get_secret_value(),
        embeddings=get_embedding_model(),
    )
    app.state.vector_db = vector_db

    if await vector_db.is_empty():
        logger.info("Loading knowledge base...")
        pdf_loader: PdfLoader = get_pdf_loader(vectore_repository=vector_db)
        from pathlib import Path

        pdf_file_path = Path(__file__).parent.parent / "data" / "sample.pdf"
        await pdf_loader.load_document(file_path=pdf_file_path)
        logger.info("Loaded knowledge base successfully")
    yield

    await app.state.vector_db.close()


app = FastAPI(lifespan=lifespan)
app.include_router(routers)


@app.get("/")
def root():
    return "Semantic Search Engine is running..."
