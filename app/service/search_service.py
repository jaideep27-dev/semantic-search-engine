from langchain.chat_models import BaseChatModel
from app.database.vector.base import BaseVectorRepository
from app.prompts.system import prompt
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document


def format_context(docs: list[Document]) -> str:
    formatted = []
    for doc in docs:
        filename = doc.metadata.get("source", "unknown").split("/")[-1]
        formatted.append(f"<source_id={doc.id}, file={filename}>\n{doc.page_content}")
    return "\n\n".join(formatted)


class SearchService:
    def __init__(self, vector_store: BaseVectorRepository, llm: BaseChatModel):
        self._vector_store = vector_store
        self._llm = llm
        self._retriever_chain = prompt | self._llm | StrOutputParser()

    async def search(self, query: str):
        retriever = self._vector_store.as_retriever()
        relevant_docs = await retriever.ainvoke(query)

        async for chunk in self._retriever_chain.astream(
            {"context": format_context(relevant_docs), "query": query}
        ):
            yield chunk
