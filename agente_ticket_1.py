'''
    Classificação de tickets de atendimento ao cliente.
    Este script demonstra um fluxo de classificação e roteamento de tickets de atendimento ao cliente usando um modelo local via Ollama (gemma4:e4b) e a biblioteca LangGraph para gerenciar o estado do grafo.
    Deste arquivo iriginou os demais
    arquivo utilizado para simular o fluxo de atendimento automatizado com classificação, agentes especializados e aprovação humana (HITL).
'''

from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

# ==============================================================================
# 1. Configuração do modelo local via Ollama (gemma4:e4b)
# ==============================================================================
MODEL_NAME = "gemma4:e4b"

llm_classifier = ChatOllama(model=MODEL_NAME, temperature=0.0)
llm_agents = ChatOllama(model=MODEL_NAME, temperature=0.2)

IntentType = Literal["SUPORTE_TECNICO", "FINANCEIRO", "RETENCAO"]


# classificação de intenção do ticket com saída estruturada, usando Pydantic para validação e documentação
class ClassificacaoTicket(BaseModel):
    intencao: IntentType = Field(
        description="Categoria principal do ticket: SUPORTE_TECNICO, FINANCEIRO ou RETENCAO."
    )
    motivo_curto: str = Field(
        description="Justificativa objetiva em uma frase curta para auditoria."
    )


structured_classifier = llm_classifier.with_structured_output(ClassificacaoTicket)


# ==============================================================================
# 2. Estado do grafo no LangGraph
# ==============================================================================
class TicketState(TypedDict):
    ticket_id: str
    assunto: str
    corpo_email: str
    intencao: IntentType
    motivo_classificacao: str
    agente_responsavel: str
    resposta_sugerida: str
    escalar_humano: bool


# ==============================================================================
# 3. Nós especializados (Multi-Agente)
# ==============================================================================
def no_classificador(state: TicketState) -> dict:
    """Classifica a intenção do e-mail usando saída estruturada."""
    system_prompt = (
        "Você é um classificador de tickets de atendimento ao cliente.\n"
        "Classifique o e-mail estritamente em uma das três categorias:\n"
        "- SUPORTE_TECNICO: bugs, erros, falhas de login, integrações, lentidão, API, configuração.\n"
        "- FINANCEIRO: cobrança duplicada, boleto, nota fiscal, reembolso, cartão, atualização de dados de pagamento.\n"
        "- RETENCAO: pedido de cancelamento, insatisfação com preço/valor, ameaça de churn, downgrade ou pausa de plano.\n"
        "Se houver dúvida entre retenção e financeiro, priorize RETENCAO quando o foco for cancelar ou encerrar contrato."
    )
    user_prompt = f"Assunto: {state['assunto']}\nMensagem:\n{state['corpo_email']}"

    resultado: ClassificacaoTicket = structured_classifier.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )
    return {
        "intencao": resultado.intencao,
        "motivo_classificacao": resultado.motivo_curto,
    }


def rotear_por_intencao(state: TicketState) -> IntentType:
    """Roteia o fluxo para o agente especialista correspondente."""
    return state["intencao"]


def no_agente_suporte(state: TicketState) -> dict:
    """Agente especialista em Suporte Técnico."""
    system_prompt = (
        "Você é o Agente de Suporte Técnico N1/N2 da Empresa X. Responda em português.\n"
        "Objetivo: diagnosticar o problema técnico, pedir logs/evidências essenciais e propor passos seguros.\n"
        "Regra: nunca invente correções ou status de incidente; se exigir acesso interno ou bug crítico, indique escalonamento."
    )
    prompt = f"Ticket {state['ticket_id']} | Assunto: {state['assunto']}\nCorpo:\n{state['corpo_email']}"
    resp = llm_agents.invoke([SystemMessage(content=system_prompt), HumanMessage(content=prompt)])

    texto = resp.content.strip()
    escalar = any(k in texto.lower() for k in ["escalar", "equipe técnica", "engenharia"])
    return {
        "agente_responsavel": "AgenteSuporteTecnico",
        "resposta_sugerida": texto,
        "escalar_humano": escalar,
    }


def no_agente_financeiro(state: TicketState) -> dict:
    """Agente especialista em Financeiro e Faturamento."""
    system_prompt = (
        "Você é o Agente Financeiro da Empresa X. Responda em português.\n"
        "Regras obrigatórias:\n"
        "1. Nunca processe ou prometa reembolso sem confirmar o número do pedido/fatura.\n"
        "2. Explique prazos de cobrança/NF de forma clara e objetiva.\n"
        "3. Se houver divergência de valor ou estorno sensível, marque para validação humana."
    )
    prompt = f"Ticket {state['ticket_id']} | Assunto: {state['assunto']}\nCorpo:\n{state['corpo_email']}"
    resp = llm_agents.invoke([SystemMessage(content=system_prompt), HumanMessage(content=prompt)])

    texto = resp.content.strip()
    escalar = "reembolso" in state["corpo_email"].lower() or "estorno" in state["corpo_email"].lower()
    return {
        "agente_responsavel": "AgenteFinanceiro",
        "resposta_sugerida": texto,
        "escalar_humano": escalar,
    }


def no_agente_retencao(state: TicketState) -> dict:
    """Agente especialista em Retenção e CS."""
    system_prompt = (
        "Você é o Agente de Retenção da Empresa X. Responda em português, com empatia e objetividade.\n"
        "Objetivo: entender o motivo da saída, oferecer alternativas adequadas (pausa, ajuste de plano ou orientação) "
        "e respeitar a decisão do cliente sem insistência excessiva.\n"
        "Se o cliente exigir cancelamento imediato definitivo, registre a solicitação e encaminhe para confirmação/execução."
    )
    prompt = f"Ticket {state['ticket_id']} | Assunto: {state['assunto']}\nCorpo:\n{state['corpo_email']}"
    resp = llm_agents.invoke([SystemMessage(content=system_prompt), HumanMessage(content=prompt)])

    texto = resp.content.strip()
    return {
        "agente_responsavel": "AgenteRetencao",
        "resposta_sugerida": texto,
        "escalar_humano": True,
    }


# ==============================================================================
# 4. Construção do Grafo (StateGraph)
# ==============================================================================
builder = StateGraph(TicketState)

builder.add_node("classificador", no_classificador)
builder.add_node("SUPORTE_TECNICO", no_agente_suporte)
builder.add_node("FINANCEIRO", no_agente_financeiro)
builder.add_node("RETENCAO", no_agente_retencao)

builder.add_edge(START, "classificador")
builder.add_conditional_edges(
    "classificador",
    rotear_por_intencao,
    {
        "SUPORTE_TECNICO": "SUPORTE_TECNICO",
        "FINANCEIRO": "FINANCEIRO",
        "RETENCAO": "RETENCAO",
    },
)
builder.add_edge("SUPORTE_TECNICO", END)
builder.add_edge("FINANCEIRO", END)
builder.add_edge("RETENCAO", END)

app_tickets = builder.compile()


# ==============================================================================
# 5. Simulação com 20 e-mails de tickets
# ==============================================================================
EMAILS_SIMULADOS = [
    ("TCK-001", "Erro 500 ao exportar relatório CSV", "Olá, toda vez que clico em exportar CSV no painel aparece erro 500. Já testei em aba anônima.", "SUPORTE_TECNICO"),
    ("TCK-002", "Cobrança duplicada no cartão", "Bom dia, notei duas cobranças iguais no meu cartão neste mês referente ao plano Pro.", "FINANCEIRO"),
    ("TCK-003", "Quero cancelar minha assinatura", "Boa tarde, não vamos mais utilizar a ferramenta no próximo mês e quero cancelar a assinatura.", "RETENCAO"),
    ("TCK-004", "Webhook não está disparando", "Os eventos de pagamento aprovado pararam de chegar no nosso endpoint desde ontem às 18h.", "SUPORTE_TECNICO"),
    ("TCK-005", "Segunda via do boleto vencido", "Preciso do boleto atualizado com vencimento para esta sexta-feira para pagamento da empresa.", "FINANCEIRO"),
    ("TCK-006", "Preço alto para o uso atual", "Estamos achando o valor mensal caro para o pouco uso da equipe. Existe opção mais barata?", "RETENCAO"),
    ("TCK-007", "Não recebo o código de 2FA", "Estou tentando fazer login, mas o código de autenticação em duas etapas não chega no meu e-mail.", "SUPORTE_TECNICO"),
    ("TCK-008", "Solicitação de nota fiscal de serviços", "Olá, preciso da NF-e referente ao pagamento realizado no dia 03/12 para contabilidade.", "FINANCEIRO"),
    ("TCK-009", "Quero encerrar minha conta", "Por favor, encerrem minha conta e removam nossos dados conforme a política vigente.", "RETENCAO"),
    ("TCK-010", "App mobile travando ao abrir anexos", "No Android, o aplicativo fecha sozinho sempre que tento abrir um PDF anexado ao chamado.", "SUPORTE_TECNICO"),
    ("TCK-011", "Pedido de reembolso por renovação automática", "A assinatura renovou hoje sem eu lembrar e gostaria de pedir o reembolso do valor cobrado.", "FINANCEIRO"),
    ("TCK-012", "Pensando em migrar para concorrente", "Temos encontrado algumas limitações e estamos avaliando outro fornecedor. Dá para conversar?", "RETENCAO"),
    ("TCK-013", "Token da API retornando inválido", "Geramos um novo token de integração hoje, mas todas as requisições retornam 401 unauthorized.", "SUPORTE_TECNICO"),
    ("TCK-014", "Trocar forma de pagamento da assinatura", "Quero alterar o cartão cadastrado para faturamento recorrente antes da próxima cobrança.", "FINANCEIRO"),
    ("TCK-015", "Pausar assinatura por 2 meses", "Entraremos em recesso e não usaremos o sistema em janeiro e fevereiro. Dá para pausar em vez de cancelar?", "RETENCAO"),
    ("TCK-016", "Dashboard demorando mais de 30 segundos", "O carregamento dos gráficos na tela inicial está muito lento hoje para todo o time.", "SUPORTE_TECNICO"),
    ("TCK-017", "Divergência no valor da última fatura", "A fatura veio com valor maior do que o contratado. Podem verificar o que houve?", "FINANCEIRO"),
    ("TCK-018", "Insatisfeito com o atendimento e quero sair", "Tive problemas na semana passada e fiquei frustrado. Quero cancelar o plano anual.", "RETENCAO"),
    ("TCK-019", "Permissão de usuário não salva", "Quando marco um membro como administrador e salvo, a permissão volta para leitura.", "SUPORTE_TECNICO"),
    ("TCK-020", "Comprovante de pagamento para estorno", "Segue o comprovante do Pix enviado por engano; peço orientação para devolução do valor.", "FINANCEIRO"),
]


def executar_simulacao(emails: list[tuple[str, str, str, str]]) -> None:
    acertos = 0
    total = len(emails)

    for ticket_id, assunto, corpo, esperado in emails:
        estado_final = app_tickets.invoke(
            {
                "ticket_id": ticket_id,
                "assunto": assunto,
                "corpo_email": corpo,
                "intencao": "SUPORTE_TECNICO",
                "motivo_classificacao": "",
                "agente_responsavel": "",
                "resposta_sugerida": "",
                "escalar_humano": False,
            }
        )

        detectado = estado_final["intencao"]
        ok = detectado == esperado
        acertos += int(ok)
        status = "OK  " if ok else "ERRO"

        print(f"[{status}] {ticket_id} | Esp: {esperado:15s} | Det: {detectado:15s} | Agente: {estado_final['agente_responsavel']}")
        print(f"       Motivo: {estado_final['motivo_classificacao']} | Escalar humano: {estado_final['escalar_humano']}")
        print(f"       Resposta: {estado_final['resposta_sugerida'][:140].replace(chr(10), ' ')}...")
        print("-" * 95)

    print(f"\nAcurácia na simulação ({total} e-mails): {acertos}/{total} ({acertos / total:.0%})")


if __name__ == "__main__":
    executar_simulacao(EMAILS_SIMULADOS)
