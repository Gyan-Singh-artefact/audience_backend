from typing import Dict, Any, Text, List
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_core.vectorstores import VectorStore
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_postgres import PGVector
from src.constants import (
    POSTGRES_USER,
    POSTGRES_PASSWORD,
    POSTGRES_HOST,
    POSTGRES_PORT,
)


class ContextProvider:
    """Context provider class to get context from the database."""

    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vector_store = self.get_vector_store(
            self.embeddings, database="test_rag_das"
        )
        self.retriever = self.vector_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"k": 5, "score_threshold": 0.1},
        )

    async def get_context(self, *args, **kwargs) -> Dict[Text, Any]:
        """Get context from the database."""
        return await self.retriever.ainvoke(*args, **kwargs)

    def get_vector_store(self, embeddings: Embeddings, database: Text) -> VectorStore:
        """Get the vector store"""

        vector_store = PGVector(
            async_mode=True,
            embeddings=embeddings,
            collection_name="reports",
            connection=f"postgresql+psycopg://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{database}",
        )

        return vector_store

    async def vectorize_report(
        self,
        report: List[Dict[Text, Text]],
        report_id: Text,
        user_id: Text,
    ) -> None:
        """Vectorize the report"""
        docs = []
        for segment in report:
            segment_name = segment["title"]
            del segment["title"]
            for section, text in segment.items():
                text = f"**{segment_name}** {section}: {text}"
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"report_id": report_id, "user_id": user_id},
                    )
                )
        await self.vector_store.aadd_documents(docs)
