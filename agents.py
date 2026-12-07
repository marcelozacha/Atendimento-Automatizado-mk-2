'''
    Agentes de atendimento automatizado.
    Este módulo contém funções para cada agente especializado (Suporte Técnico, Financeiro, Reembolso e Retenção), que recebem o estado do ticket e retornam a resposta sugerida, o agente responsável e se requer aprovação humana (HITL).
    Classificação + Sentimento + Agentes Especialistas
    
'''
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama
from config import MODEL_AGENT, MODEL_CLASSIFIER
from schemas import ClassificacaoESentimento, TicketState
from tools_toolkit import (
    TOOLKIT_FINANCEIRO,
    TOOLKIT_REEMBOLSO,
    TOOLKIT_RETENCAO,
    TOOLKIT_SUPORTE,
)

_llm_classificador = ChatOllama(model=MODEL_CLASSIFIER, temperature=0.0).with_structured_output(
    ClassificacaoESentimento
)


async def _executar_agente_com_tools_async(
    system_prompt: str,
    user_prompt: str,
    tools: list,
) -> str:
    llm_com_tools = ChatOllama(model=MODEL_AGENT, temperature=0.2).bind_tools(tools)
    tool_map = {t.name: t for t in tools}

    mensagens = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    ai_msg = await llm_com_tools.ainvoke(mensagens)
    mensagens.append(ai_msg)

    for call in getattr(ai_msg, "tool_calls", []) or []:
        ferramenta = tool_map.get(call["name"])
        if ferramenta:
            resultado_tool = await ferramenta.ainvoke(call["args"])
            mensagens.append(
                ToolMessage(content=str(resultado_tool), tool_call_id=call["id"])
            )

    resposta_final = await llm_com_tools.ainvoke(mensagens)
    return resposta_final.content.strip()


async def no_classificar_e_analisar_sentimento(state: TicketState) -> dict:
    sys_prompt = (
        "Você classifica tickets de atendimento ao cliente em português.\n"
        "Categorias:\n"
        "- REEMBOLSO: pedido explícito de reembolso, estorno ou devolução de valor pago.\n"
        "- FINANCEIRO: cobrança duplicada, boleto, NF-e, divergência de fatura, troca de pagamento.\n"
        "- RETENCAO: cancelamento de assinatura/conta, insatisfação com preço/valor, pausa de plano, risco de churn.\n"
        "- SUPORTE_TECNICO: bugs, erros HTTP/app, falhas de integração/webhook/2FA/token, lentidão, permissões.\n"
        "Sentimentos: POSITIVO, NEUTRO ou NEGATIVO.\n"
        "Marque exige_aprovacao_humana=True se a solicitação for ambígua ou envolver exceção/risco."
    )
    conteudo = f"Assunto: {state['assunto']}\nMensagem:\n{state['texto_processado']}"
    res: ClassificacaoESentimento = await _llm_classificador.ainvoke(
        [SystemMessage(content=sys_prompt), HumanMessage(content=conteudo)]
    )

    precisa_hitl = res.intencao == "REEMBOLSO" or res.exige_aprovacao_humana
    motivo_hitl = (
        "Solicitação de reembolso exige validação humana antes do estorno."
        if res.intencao == "REEMBOLSO"
        else ("Classificação ou caso marcado para revisão humana." if res.exige_aprovacao_humana else "")
    )

    return {
        "intencao": res.intencao,
        "sentimento": res.sentimento,
        "confianca": res.confianca,
        "motivo_classificacao": res.motivo,
        "requer_hitl": precisa_hitl,
        "motivo_hitl": motivo_hitl,
    }


async def no_agente_suporte(state: TicketState) -> dict:
    sys = (
        "Você é o Agente de Suporte Técnico. Responda em português de forma objetiva.\n"
        "Use `buscar_politica_rag` para seguir os runbooks e peça evidências técnicas necessárias."
    )
    user = (
        f"Ticket {state['ticket_id']} | Sentimento: {state['sentimento']}\n"
        f"Assunto: {state['assunto']}\nMensagem: {state['texto_processado']}"
    )
    texto = await _executar_agente_com_tools_async(sys, user, TOOLKIT_SUPORTE)
    return {"agente_responsavel": "AgenteSuporteTecnico", "resposta_sugerida": texto}


async def no_agente_financeiro(state: TicketState) -> dict:
    sys = (
        "Você é o Agente Financeiro. Responda em português com clareza.\n"
        "Use `buscar_politica_rag` e `consultar_pedido_mock`. Nunca prometa estorno sem validação."
    )
    user = (
        f"Ticket {state['ticket_id']} | Sentimento: {state['sentimento']}\n"
        f"Assunto: {state['assunto']}\nMensagem: {state['texto_processado']}"
    )
    texto = await _executar_agente_com_tools_async(sys, user, TOOLKIT_FINANCEIRO)
    return {"agente_responsavel": "AgenteFinanceiro", "resposta_sugerida": texto}


async def no_agente_reembolso(state: TicketState) -> dict:
    sys = (
        "Você é o Agente de Reembolso. Responda em português, com empatia e precisão.\n"
        "Use `buscar_politica_rag`, `consultar_pedido_mock` e `preparar_solicitacao_reembolso`.\n"
        "Deixe claro que o estorno passará por aprovação humana antes da conclusão."
    )
    user = (
        f"Ticket {state['ticket_id']} | Sentimento: {state['sentimento']}\n"
        f"Assunto: {state['assunto']}\nMensagem: {state['texto_processado']}"
    )
    texto = await _executar_agente_com_tools_async(sys, user, TOOLKIT_REEMBOLSO)
    return {
        "agente_responsavel": "AgenteReembolso",
        "resposta_sugerida": texto,
        "requer_hitl": True,
        "motivo_hitl": state["motivo_hitl"] or "Reembolso requer aprovação humana.",
    }


async def no_agente_retencao(state: TicketState) -> dict:
    sys = (
        "Você é o Agente de Retenção. Responda em português com empatia, sem insistência abusiva.\n"
        "Use `buscar_politica_rag` e `registrar_proposta_retencao` para oferecer pausa/ajuste ou encaminhar cancelamento."
    )
    user = (
        f"Ticket {state['ticket_id']} | Sentimento: {state['sentimento']}\n"
        f"Assunto: {state['assunto']}\nMensagem: {state['texto_processado']}"
    )
    texto = await _executar_agente_com_tools_async(sys, user, TOOLKIT_RETENCAO)
    return {"agente_responsavel": "AgenteRetencao", "resposta_sugerida": texto}
