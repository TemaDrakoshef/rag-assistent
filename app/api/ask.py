from typing import Annotated

from fastapi import APIRouter, Depends
from langchain_core.language_models import BaseChatModel
from sqlalchemy.orm import Session

from app.ai.llm import get_llm
from app.models.session import get_db
from app.schemas.ask import AgentChatRequest, ChatRequest
from app.services.chat import answer, answer_agent

ask_router = APIRouter(prefix="/ai", tags=["AI"])


@ask_router.post("/ask")
async def ask(
    payload: ChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
    db: Annotated[Session, Depends(get_db)],
):
    response = answer(db=db, question=payload.question, llm=llm)

    if response.needs_human_support:
        print("Нужна помощь")

    return response


@ask_router.post("/agent/ask")
async def ask_agent(
    payload: AgentChatRequest,
    llm: Annotated[BaseChatModel, Depends(get_llm)],
):
    return answer_agent(
        question=payload.question,
        thread_id=payload.thread_id,
        llm=llm,
    )
