from llama_index.llms.openai_like import OpenAILike

from core.config import get_settings


def get_llm() -> OpenAILike:
    settings = get_settings()
    return OpenAILike(
        model=settings.llm_model,
        api_base=settings.siliconflow_base_url,
        api_key=settings.siliconflow_api_key,
        is_chat_model=True,
        is_function_calling_model=False,
        context_window=64000,
        max_tokens=4096,
        temperature=0.2,
    )
