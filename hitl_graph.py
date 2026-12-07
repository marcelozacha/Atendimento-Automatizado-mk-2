'''
    Grafo LangGraph com estado para atendimento automatizado com classificação, RAG híbrido e HITL.
    Este módulo define o grafo de estado para o fluxo de atendimento automatizado, incluindo nós
    para guardrails, classificação de intenção e sentimento, recuperação de documentos via RAG híbrido, agentes especializados e aprovação humana (HITL).

'''
import asyncio
from contextlib import asynccontextmanager
from typing import AsyncIterator, Literal

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from agents import (
    no_agente_financeiro,
    no_agente_reembolso,
    no_agente_retencao,
    no_agente_suporte,
    no_classificar_e_analisar_sentimento,
)
from config import SQLITE_CHECKPOINT_PATH
from guardrails import aplicar_guardrail
from rag_chroma import rag_service
from schemas import TicketState


async def no_guardrail(state: TicketState) -> dict:
    texto_bruto = f"{state['assunto']}\n{state['corpo_email']}"
    res = await asyncio.to_thread(aplicar_guardrail, texto_bruto)
    if not res.seguro:
        return {
            "guardrail_aprovado": False,
            "ameaca_detectada": res.ameaca,
            "motivo_guardrail": res.motivo,
            "texto_processado": res.texto_sanitizado,
            "status_final": "BLOQUEADO",
            "resposta_sugerida": f"Solicitação bloqueada pelo guardrail ({res.ameaca}): {res.motivo}",
        }
    return {
        "guardrail_aprovado": True,
        "ameaca_detectada": res.ameaca,
        "motivo_guardrail": res.motivo,
        "texto_processado": res.texto_sanitizado,
    }


def rota_pos_guardrail(state: TicketState) -> Literal["BLOQUEADO", "CLASSIFICAR"]:
    return "CLASSIFICAR" if state["guardrail_aprovado"] else "BLOQUEADO"


async def no_rag_hibrido(state: TicketState) -> dict:
    consulta = f"{state['assunto']} - {state['texto_processado']}"
    docs = await rag_service.aconsultar(consulta)
    return {"documentos_recuperados": docs}


def rota_agente(state: TicketState) -> str:
    return state["intencao"]


async def no_hitl_aprovacao(state: TicketState) -> dict:
    if not state.get("requer_hitl"):
        return {"status_final": "CONCLUIDO"}

    decisao = interrupt(
        {
            "ticket_id": state["ticket_id"],
            "intencao": state["intencao"],
            "sentimento": state["sentimento"],
            "motivo_hitl": state["motivo_hitl"],
            "resposta_sugerida": state["resposta_sugerida"],
        }
    )

    aprovado = bool(decisao.get("aprovado", False)) if isinstance(decisao, dict) else False
    obs = decisao.get("observacao", "") if isinstance(decisao, dict) else str(decisao)
    resposta_editada = (
        decisao.get("resposta_editada") if isinstance(decisao, dict) else None
    )

    resposta_original = state["resposta_sugerida"]
    editada = False
    if isinstance(resposta_editada, str) and resposta_editada.strip():
        if resposta_editada.strip() != resposta_original.strip():
            editada = True
        resposta_base = resposta_editada.strip()
    else:
        resposta_base = resposta_original

    if aprovado:
        marcador = "[HITL APROVADO - EDITADO]" if editada else "[HITL APROVADO]"
        resposta_final = f"{resposta_base}\n\n{marcador} {obs}".strip()
    else:
        resposta_final = f"{resposta_base}\n\n[HITL REPROVADO] {obs}".strip()

    return {
        "decisao_humana": {
            "aprovado": aprovado,
            "observacao": obs,
            "editada_pelo_analista": editada,
            "resposta_original": resposta_original,
        },
        "resposta_sugerida": resposta_final,
        "status_final": "CONCLUIDO",
    }


def _montar_state_graph() -> StateGraph:
    builder = StateGraph(TicketState)

    builder.add_node("guardrail", no_guardrail)
    builder.add_node("classificador", no_classificar_e_analisar_sentimento)
    builder.add_node("rag", no_rag_hibrido)
    builder.add_node("SUPORTE_TECNICO", no_agente_suporte)
    builder.add_node("FINANCEIRO", no_agente_financeiro)
    builder.add_node("REEMBOLSO", no_agente_reembolso)
    builder.add_node("RETENCAO", no_agente_retencao)
    builder.add_node("hitl", no_hitl_aprovacao)

    builder.add_edge(START, "guardrail")
    builder.add_conditional_edges(
        "guardrail",
        rota_pos_guardrail,
        {"BLOQUEADO": END, "CLASSIFICAR": "classificador"},
    )
    builder.add_edge("classificador", "rag")
    builder.add_conditional_edges(
        "rag",
        rota_agente,
        {
            "SUPORTE_TECNICO": "SUPORTE_TECNICO",
            "FINANCEIRO": "FINANCEIRO",
            "REEMBOLSO": "REEMBOLSO",
            "RETENCAO": "RETENCAO",
        },
    )

    for destino in ["SUPORTE_TECNICO", "FINANCEIRO", "REEMBOLSO", "RETENCAO"]:
        builder.add_edge(destino, "hitl")

    builder.add_edge("hitl", END)
    return builder


@asynccontextmanager
async def abrir_grafo_sqlite_async() -> AsyncIterator[tuple]:
    async with AsyncSqliteSaver.from_conn_string(SQLITE_CHECKPOINT_PATH) as checkpointer:
        grafo = _montar_state_graph().compile(checkpointer=checkpointer)
        yield grafo, checkpointer
