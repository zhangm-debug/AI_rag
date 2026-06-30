from core.config import get_settings


def get_default_prompt_template() -> str:
    return get_settings().rag_prompt_template


def render_prompt(question: str, context: str, prompt_template: str | None = None) -> str:
    template = prompt_template or get_default_prompt_template()
    return template.format(question=question, context=context)
