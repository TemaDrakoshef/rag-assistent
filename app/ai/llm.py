from functools import cache

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from app.config import settings


@cache
def get_llm() -> BaseChatModel:
    return init_chat_model(
        model=settings.chat_model,
        model_provider=settings.chat_model_provider,
        base_url=settings.chat_base_url,
        timeout=20,
        max_retries=0,
        temperature=1,  # возможно будут галюцинации на 1
    )
