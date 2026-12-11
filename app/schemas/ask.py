from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str


class AgentChatRequest(BaseModel):
    question: str
    thread_id: str


class ChatAnswer(BaseModel):
    answer: str
    source_ids: list[int] = Field(description="ID использованных документов")
    needs_human_support: bool = Field(description="Требуется ли помощь поддержки")


class ChatResponse(ChatAnswer):
    question: str
