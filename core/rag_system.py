"""Sistema RAG: carga de documentos, embeddings, vector store y retrieval."""

from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


class RAGSystem:
    """Gestiona los embeddings y la recuperacion de fragmentos relevantes."""

    def __init__(self, documents_dir: str = "documents") -> None:
        self.documents_dir = Path(documents_dir)

        # Modelo de embeddings de OpenAI para representar el texto como vectores.
        # Este modelo convierte texto en vectores numéricos.
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small"
        )

        # Vector store en memoria.
        # No guarda los vectores en disco: existen solo mientras dura la ejecución.
        self.vector_store = InMemoryVectorStore(
            embedding=self.embeddings
        )

        # Splitter para dividir documentos largos en fragmentos manejables.
        # El solape ayuda a no perder contexto entre fragmentos consecutivos.
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=120
        )

    def load_documents(self) -> int:
        """Carga, trocea y vectoriza los documentos markdown.

        1. Busca los .md en self.documents_dir.
        2. Crea un Document de LangChain por fichero.
        3. Trocea los documentos con el splitter.
        4. Añade los fragmentos al vector store.
        5. Devuelve el numero de fragmentos indexados.
        """
        if not self.documents_dir.exists():
            raise FileNotFoundError(
                f"No existe la carpeta de documentos: {self.documents_dir}"
            )

        markdown_files = sorted(self.documents_dir.glob("*.md"))

        if not markdown_files:
            raise FileNotFoundError(
                f"No se encontraron documentos .md en: {self.documents_dir}"
            )

        documents: list[Document] = []

        for file_path in markdown_files:
            content = file_path.read_text(encoding="utf-8")

            document = Document(
                page_content=content,
                metadata={
                    "source": file_path.name,
                    "path": str(file_path)
                }
            )

            documents.append(document)

        chunks = self.splitter.split_documents(documents)

        if not chunks:
            raise ValueError(
                "Los documentos se cargaron, pero no se generaron fragmentos."
            )

        self.vector_store.add_documents(chunks)

        return len(chunks)

    def retrieve(self, query: str, k: int = 4) -> list[Document]:
        """Devuelve los k fragmentos mas relevantes para la consulta."""
        if not query or not query.strip():
            raise ValueError("La consulta no puede estar vacia.")

        return self.vector_store.similarity_search(
            query=query,
            k=k
        )

    def retrieve_context(self, query: str, k: int = 4) -> str:
        """Devuelve los fragmentos relevantes formateados para el prompt."""
        context, _ = self.retrieve_context_with_sources(query=query, k=k)
        return context

    def retrieve_context_with_sources(
        self,
        query: str,
        k: int = 4,
    ) -> tuple[str, list[str]]:
        """Devuelve el contexto recuperado y los nombres de sus fuentes."""
        retrieved_docs = self.retrieve(query=query, k=k)

        if not retrieved_docs:
            return "No se encontro informacion relevante en los documentos.", []

        formatted_chunks: list[str] = []
        sources: list[str] = []

        for index, doc in enumerate(retrieved_docs, start=1):
            source = doc.metadata.get("source", "documento_desconocido")
            if source not in sources:
                sources.append(source)

            formatted_chunk = (
                f"[Fragmento {index} | Fuente: {source}]\n"
                f"{doc.page_content}"
            )

            formatted_chunks.append(formatted_chunk)

        return "\n\n---\n\n".join(formatted_chunks), sources