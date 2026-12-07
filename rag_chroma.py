'''
    RAG (Retrieval-Augmented Generation) com Chroma para busca vetorial e BM25(rank_bm25) para busca lexical.
    Fusão de resultados via RRF (Reciprocal Rank Fusion) e rerank com LLM para priorizar trechos mais relevantes e top_k de melhores trechos.
    Este módulo implementa um sistema híbrido de recuperação de informações para tickets de atendimento ao cliente, combinando busca vetorial (Chroma) e lexical (BM25) com rerank via LLM.
    O sistema utiliza um conjunto de documentos base (políticas e runbooks) para fornecer respostas relevantes e contextualizadas aos tickets, priorizando segurança e conformidade.


'''
import asyncio
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings
from rank_bm25 import BM25Okapi
from config import (
    CHROMA_COLLECTION,
    CHROMA_DIR,
    MODEL_AGENT,
    MODEL_EMBEDDINGS,
    TOP_K_RERANK,
    TOP_K_RETRIEVAL,
)
from schemas import NotaRerank

BASE_CONHECIMENTO: list[Document] = [
    Document(
        page_content="Reembolso de renovação automática: permitido em até 7 dias corridos após a cobrança, mediante confirmação do ID do pedido e aprovação humana.",
        metadata={"area": "REEMBOLSO", "doc_id": "POL-RMB-01"},
    ),
    Document(
        page_content="Estorno por cobrança duplicada ou Pix indevido: exige comprovante/ID da transação e validação humana antes da execução financeira.",
        metadata={"area": "REEMBOLSO", "doc_id": "POL-RMB-02"},
    ),
    Document(
        page_content="Faturas, boletos e segunda via: boletos vencidos podem ser reemitidos com atualização de vencimento; divergência de valor exige conferência do contrato.",
        metadata={"area": "FINANCEIRO", "doc_id": "POL-FIN-01"},
    ),
    Document(
        page_content="Nota fiscal (NF-e): emitida automaticamente após confirmação de pagamento; reenvio pode ser solicitado informando CNPJ e data do pagamento.",
        metadata={"area": "FINANCEIRO", "doc_id": "POL-FIN-02"},
    ),
    Document(
        page_content="Retenção e cancelamento: antes do cancelamento definitivo, verificar possibilidade de pausa temporária de até 60 dias ou ajuste de plano.",
        metadata={"area": "RETENCAO", "doc_id": "POL-RET-01"},
    ),
    Document(
        page_content="Erro 500 ou lentidão em relatórios/dashboard: coletar horário exato, ID do usuário, navegador/versão e verificar status de fila ou timeout.",
        metadata={"area": "SUPORTE_TECNICO", "doc_id": "RUN-SUP-01"},
    ),
    Document(
        page_content="Falha de webhook ou token 401/2FA: validar assinatura/expiração do token, sincronia de relógio, endpoint HTTPS e pasta de spam/bloqueio de domínio.",
        metadata={"area": "SUPORTE_TECNICO", "doc_id": "RUN-SUP-02"},
    ),
    Document(
        page_content="Bug de permissão ou app mobile travando: reproduzir perfil de acesso, coletar modelo do aparelho/SO e stacktrace ou horário do crash.",
        metadata={"area": "SUPORTE_TECNICO", "doc_id": "RUN-SUP-03"},
    ),
]


class HybridChromaRerankRAG:
    def __init__(self) -> None:
        self.embeddings = OllamaEmbeddings(model=MODEL_EMBEDDINGS)
        self.vectorstore = Chroma(
            collection_name=CHROMA_COLLECTION,
            embedding_function=self.embeddings,
            persist_directory=CHROMA_DIR,
        )
        self._popular_se_vazio()
        self._corpus_docs = self._carregar_todos_docs()
        self._bm25 = BM25Okapi([self._tokenizar(d.page_content) for d in self._corpus_docs])
        self._llm_rerank = ChatOllama(model=MODEL_AGENT, temperature=0.0).with_structured_output(
            NotaRerank
        )
        self._cache_rerank: dict[tuple[str, str], list[str]] = {}

    @staticmethod
    def _tokenizar(texto: str) -> list[str]:
        return [t.strip(".,!?:;()[]{}\"'").lower() for t in texto.split() if t.strip()]

    def _popular_se_vazio(self) -> None:
        existente = self.vectorstore.get(limit=1)
        if not existente.get("ids"):
            self.vectorstore.add_documents(BASE_CONHECIMENTO)

    def _carregar_todos_docs(self) -> list[Document]:
        raw = self.vectorstore.get()
        docs: list[Document] = []
        for texto, meta in zip(raw.get("documents", []), raw.get("metadatas", [])):
            docs.append(Document(page_content=texto, metadata=meta or {}))
        return docs or BASE_CONHECIMENTO

    def _busca_hibrida(self, consulta: str, top_k: int) -> list[Document]:
        vetoriais = self.vectorstore.similarity_search(consulta, k=top_k)
        tokens_query = self._tokenizar(consulta)
        scores_bm25 = self._bm25.get_scores(tokens_query)

        indices_bm25 = sorted(
            range(len(scores_bm25)), key=lambda idx: scores_bm25[idx], reverse=True
        )[:top_k]
        lexicais = [self._corpus_docs[i] for i in indices_bm25]

        rrf_scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}
        k_rrf = 60.0

        for rank, doc in enumerate(vetoriais, start=1):
            chave = doc.page_content
            doc_map[chave] = doc
            rrf_scores[chave] = rrf_scores.get(chave, 0.0) + 1.0 / (k_rrf + rank)

        for rank, doc in enumerate(lexicais, start=1):
            chave = doc.page_content
            doc_map[chave] = doc
            rrf_scores[chave] = rrf_scores.get(chave, 0.0) + 1.0 / (k_rrf + rank)

        ordenados = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)
        return [doc_map[chave] for chave, _ in ordenados[:top_k]]

    async def _avaliar_um_doc(self, consulta: str, doc: Document) -> tuple[float, str]:
        try:
            nota: NotaRerank = await self._llm_rerank.ainvoke(
                [
                    SystemMessage(
                        content="Avalie de 0 a 10 o quanto o trecho ajuda a resolver o ticket."
                    ),
                    HumanMessage(content=f"Ticket: {consulta}\nTrecho:\n{doc.page_content}"),
                ]
            )
            score = float(nota.score)
        except Exception:
            score = 5.0
        doc_id = doc.metadata.get("doc_id", "DOC")
        return (score, f"[{doc_id}] {doc.page_content}")

    async def _rerank_async(self, consulta: str, candidatos: list[Document], top_k: int) -> list[str]:
        avaliados = await asyncio.gather(
            *(self._avaliar_um_doc(consulta, doc) for doc in candidatos)
        )
        avaliados_ordenados = sorted(avaliados, key=lambda x: x[0], reverse=True)
        return [texto for _, texto in avaliados_ordenados[:top_k]]

    async def aconsultar(self, consulta: str) -> list[str]:
        chave_cache = (consulta.strip().lower(), f"{TOP_K_RETRIEVAL}:{TOP_K_RERANK}")
        if chave_cache in self._cache_rerank:
            return self._cache_rerank[chave_cache]

        candidatos = await asyncio.to_thread(self._busca_hibrida, consulta, TOP_K_RETRIEVAL)
        resultado = await self._rerank_async(consulta, candidatos, TOP_K_RERANK)
        self._cache_rerank[chave_cache] = resultado
        return resultado

    def consultar(self, consulta: str) -> list[str]:
        try:
            asyncio.get_running_loop()
            novo_loop = asyncio.new_event_loop()
            try:
                return novo_loop.run_until_complete(self.aconsultar(consulta))
            finally:
                novo_loop.close()
        except RuntimeError:
            return asyncio.run(self.aconsultar(consulta))


rag_service = HybridChromaRerankRAG()
