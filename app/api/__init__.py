from fastapi import APIRouter

from .ask import ask_router

v1_router = APIRouter(prefix="/api/v1")
v1_router.include_router(ask_router)

__all__ = ["v1_router"]
