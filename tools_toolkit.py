'''
    Ferramentas (tools) para agentes especializados.
    Este módulo contém funções de ferramentas (tools) que podem ser usadas pelos agentes especializados (Suporte Técnico, Financeiro, Reembolso e Retenção) 
    para buscar informações, consultar pedidos simulados, preparar rascunhos de reembolso e registrar propostas de retenção.

'''

from langchain_core.tools import tool
from rag_chroma import rag_service


@tool
def buscar_politica_rag(consulta: str) -> str:
    """Busca políticas internas, regras de reembolso e runbooks técnicos usando RAG híbrido com rerank."""
    trechos = rag_service.consultar(consulta)
    return "\n".join(f"- {t}" for t in trechos)


@tool
def consultar_pedido_mock(identificador: str) -> str:
    """Consulta status simulado de pedido ou fatura para apoio ao agente."""
    return (
        f"Consulta simulada para '{identificador}': status=PAGO, "
        "elegivel_analise_reembolso=True, observacao=confirmar_manualmente_antes_de_estornar."
    )


@tool
def preparar_solicitacao_reembolso(pedido_ou_motivo: str, valor_estimado: str = "a confirmar") -> str:
    """Prepara rascunho de reembolso para aprovação humana (HITL); não executa estorno sozinho."""
    return (
        f"Rascunho de reembolso criado (aguardando HITL): item='{pedido_ou_motivo}', "
        f"valor={valor_estimado}, acao=ESTORNO_PENDENTE_APROVACAO."
    )


@tool
def registrar_proposta_retencao(motivo_saida: str) -> str:
    """Registra alternativa de retenção (pausa/ajuste) ou encaminhamento de cancelamento."""
    return f"Proposta de retenção registrada para o motivo: '{motivo_saida}'."


TOOLKIT_SUPORTE = [buscar_politica_rag]
TOOLKIT_FINANCEIRO = [buscar_politica_rag, consultar_pedido_mock]
TOOLKIT_REEMBOLSO = [buscar_politica_rag, consultar_pedido_mock, preparar_solicitacao_reembolso]
TOOLKIT_RETENCAO = [buscar_politica_rag, registrar_proposta_retencao]
