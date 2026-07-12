from typing import Callable, Tuple

from src.classifier import build_structured_llm, make_classify_fn
from src.models import Classification


def build_runtime(
    model: str = "qwen2.5:3b-instruct",
) -> Tuple[Callable[[str], Classification], Callable[[str], str]]:
    """Wire real Ollama-backed classify + respond callables."""
    from langchain_ollama import ChatOllama

    classify_fn = make_classify_fn(build_structured_llm(model))
    chat = ChatOllama(model=model, temperature=0)
    respond_fn = lambda prompt: chat.invoke(prompt).content  # noqa: E731
    return classify_fn, respond_fn


def ollama_available(model: str = "qwen2.5:3b-instruct") -> bool:
    try:
        import ollama

        names = [m.get("model", "") for m in ollama.list().get("models", [])]
        return any(model.split(":")[0] in n for n in names)
    except Exception:
        return False
