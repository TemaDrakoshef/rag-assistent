from typing import Annotated

from fastapi import APIRouter, Depends
from langchain_core.language_models import BaseChatModel
from sqlalchemy.orm import Session

from app.ai.llm import get_llm
from app.models.session import get_db
from app.schemas.ask import ChatRequest, ChatResponse
from app.services.chat import answer

ask_router = APIRouter(prefix="/ai", tags=["AI"])


@ask_router.post("/ask")
async def ask(
    payload: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    db: Annotated[Session, Depends(get_db)],
):
    return ChatResponse(
        answer=answer(db=db, question=payload.question, llm=llm),
        question=payload.question,
    )
