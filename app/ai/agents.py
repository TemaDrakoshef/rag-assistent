from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.tools import tool
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver

from app.ai.prompts import SYSTEM_PROMPT
from app.models.session import SessionLocal
from app.services.knowledge import get_context
from app.schemas.ask import ChatAnswer

KNOWLEDGE_AGENT_PROMPT = (
    SYSTEM_PROMPT
    + """
Ты агент, которому доступен инструмент search_base.
На вопросы об инструкциях и возможностях сервиса сначала вызывай search_base.
Передай в question вопрос пользователя. До результата инструмента у тебя нет
контекста: нельзя сразу отвечать или утверждать, что информации нет.
После поиска дай содержательный ответ по найденным фрагментам.
«Сбросить пароль» и «восстановить пароль» могут обозначать одну задачу.
Если инструмент вернул пустой список или данных недостаточно, сообщи об этом.
Используй только реальные ID из результата инструмента. Пример [3] в промпте
не является источником. Ссылка не заменяет текст ответа.
Финальный ответ передавай через инструмент ChatAnswer: answer содержит текст,
source_ids содержит ID использованных источников (или [] без источников),
needs_human_support показывает, нужна ли помощь поддержки.
Даже приветствие завершай вызовом ChatAnswer, а не обычным сообщением.
"""
)


memory_saver = InMemorySaver()


@tool
def search_base(question: str) -> list[dict[str, str]]:
    """Ищет инструкции SaaS-сервиса: восстановление пароля, email, подписка, вебхуки, экспорт и API.

    Вызывай перед ответом о сервисе. Возвращает тексты документов и их ID.
    """
    with SessionLocal() as db:
        return get_context(db, question=question)


def build_agent(llm: BaseChatModel):
    return create_agent(
        model=llm,
        tools=[search_base],
        system_prompt=KNOWLEDGE_AGENT_PROMPT,
        checkpointer=memory_saver,
        response_format=ToolStrategy(ChatAnswer),
    )
