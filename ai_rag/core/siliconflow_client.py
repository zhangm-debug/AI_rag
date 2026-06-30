import requests

from core.config import get_settings


def chat(messages: list[dict[str, str]], model: str | None = None, temperature: float = 0.2) -> dict:
    settings = get_settings()
    response = requests.post(
        f"{settings.siliconflow_base_url}/chat/completions",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {settings.siliconflow_api_key}",
        },
        json={
            "model": model or settings.llm_model,
            "messages": messages,
            "temperature": temperature,
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()
