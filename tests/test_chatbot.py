from types import SimpleNamespace

from core.chatbot import Chatbot


class FakeRAG:
    def retrieve_context_with_sources(
        self,
        query: str,
        k: int = 4,
    ) -> tuple[str, list[str]]:
        return "[Fragmento 1 | Fuente: documento1.md] Información relevante.", [
            "documento1.md"
        ]


class FakeLLM:
    def __init__(self) -> None:
        self.messages = []

    def invoke(self, messages: list):
        self.messages = messages
        return SimpleNamespace(content="Respuesta basada en el contexto.")


def test_answer_includes_retrieved_sources() -> None:
    llm = FakeLLM()
    chatbot = Chatbot(FakeRAG(), llm=llm)

    answer = chatbot.ask("¿Qué dice el documento?")

    assert "Respuesta basada en el contexto." in answer
    assert "Fuentes: documento1.md" in answer
    assert "Información relevante." in llm.messages[-1].content
