from fastapi import APIRouter
from app.api.v1.endpoints.query import router

routers = APIRouter()
routers.include_router(router)