from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from sqlalchemy.orm import Session

from app.ai.agents import build_agent
from app.ai.prompts import SYSTEM_PROMPT
from app.schemas.ask import ChatAnswer, ChatResponse
from app.services.knowledge import get_context


def answer(db: Session, question: str, llm: BaseChatModel) -> ChatResponse:
    context = get_context(db, question, top_k=8)

    if not context:
        return ChatResponse(
            question=question,
            answer="Извините, я не смог найти ответ на ваш вопрос.",
            source_ids=[],
            needs_human_support=True,
        )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "Контекст: {context}. Вопрос: {question}"),
        ]
    )

    llm = llm.with_structured_output(ChatAnswer)

    chain = prompt | llm
    result = chain.invoke({"context": context, "question": question})
    return ChatResponse(question=question, **result.model_dump())


def answer_agent(question: str, thread_id: str, llm: BaseChatModel) -> ChatResponse:
    agent = build_agent(llm)
    result = agent.invoke(
        {"messages": [("human", question)]},
        config={
            "configurable": {
                "thread_id": thread_id,
            }
        },
    )

    structured = result.get("structured_response")
    if structured is None:
        # Some models finish with plain text instead of the structured-output tool.
        sources = [
            m.content
            for m in result["messages"]
            if m.type == "tool" and getattr(m, "name", None) == "search_base"
        ]
        structured = llm.with_structured_output(ChatAnswer).invoke(
            [
                (
                    "system",
                    "Оформи готовый ответ в заданную схему. Не добавляй факты. "
                    "В source_ids укажи только использованные ID из результатов поиска; "
                    "если источников нет, верни []. Для приветствия needs_human_support=false; "
                    "при невозможности помочь с вопросом о сервисе needs_human_support=true.",
                ),
                (
                    "human",
                    f"Вопрос: {question}\nОтвет: {result['messages'][-1].text}"
                    f"\nРезультаты поиска: {sources}",
                ),
            ]
        )
    return ChatResponse(question=question, **structured.model_dump())
