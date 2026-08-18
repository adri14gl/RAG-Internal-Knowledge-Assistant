"""Logica del chatbot: consulta -> retrieval -> generacion -> respuesta."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from core.rag_system import RAGSystem

SYSTEM_PROMPT = (
    "Eres el asistente interno de la empresa. Responde en español, de forma "
    "clara y concisa, usando UNICAMENTE la informacion del contexto recuperado "
    "de los documentos internos. Si la respuesta no esta en el contexto, di que "
    "no dispones de esa informacion en los documentos, sin inventar nada."
)


class Chatbot:
    """Chatbot conversacional que integra el sistema RAG."""

    def __init__(self, rag_system: RAGSystem, model: str = "gpt-4.1", llm=None) -> None:
        self.rag = rag_system
        self.llm = llm if llm is not None else ChatOpenAI(model=model)
        self._history: list = []

    def ask(self, question: str) -> str:
        """Responde a la pregunta usando RAG y conserva el contexto.

          1. Recupera el contexto y las fuentes relevantes con
              self.rag.retrieve_context_with_sources(question).
        2. Construye los mensajes: SystemMessage con SYSTEM_PROMPT, el historial
           previo y un HumanMessage con el contexto recuperado + la pregunta.
        3. Invoca el modelo (self.llm.invoke) y extrae el texto de la respuesta.
        4. Guarda la pregunta y la respuesta en el historial para mantener el
           contexto conversacional.
        5. Añade las fuentes recuperadas y devuelve la respuesta.
        """
        if not question or not question.strip():
            raise ValueError("La pregunta no puede estar vacia.")

        context, sources = self.rag.retrieve_context_with_sources(question)

        user_prompt = (
            "Contexto recuperado de los documentos internos:\n"
            f"{context}\n\n"
            "Pregunta del usuario:\n"
            f"{question}\n\n"
            "Instrucciones de respuesta:\n"
            "- Responde solo con informacion presente en el contexto recuperado.\n"
            "- No inventes datos.\n"
            "- Si el contexto no contiene la respuesta, indicalo claramente.\n"
        )

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            *self._history,
            HumanMessage(content=user_prompt),
        ]

        response = self.llm.invoke(messages)

        answer = response.content

        if sources:
            answer = f"{answer}\n\nFuentes: {', '.join(sources)}"

        self._history.extend(
            [
                HumanMessage(content=question),
                AIMessage(content=answer),
            ]
        )

        return answer