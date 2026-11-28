from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.api.dependencies import SearchServiceDep

router = APIRouter(prefix="/query", tags=["query"])


@router.get("")
async def query_document(query: str, search_service: SearchServiceDep):
    return StreamingResponse(search_service.search(query), media_type="text/plain")
