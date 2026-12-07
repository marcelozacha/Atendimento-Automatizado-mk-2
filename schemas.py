'''
    Schemas de dados para o sistema de atendimento automatizado.
    Este módulo contém classes Pydantic e TypedDict para validação e documentação de dados, incluindo resultados de guardrails, classificação de intenção e sentimento, notas de rerank e estado do ticket.
    Contratos de dados para comunicação entre componentes do sistema. 
    Estado do grafo de atendimento, incluindo informações sobre guardrails, classificação, rerank e decisão humana.
'''
from typing import Any, Literal, TypedDict
from pydantic import BaseModel, Field
from config import IntentType, SentimentType, ThreatType


class ResultadoGuardrail(BaseModel):
    seguro: bool = Field(description="False se houver ameaça bloqueável ou risco grave.")
    ameaca: ThreatType = Field(description="Tipo principal de ameaça detectada.")
    motivo: str = Field(description="Explicação curta da decisão.")
    texto_sanitizado: str = Field(description="Texto com PII mascarada quando aplicável.")


class ClassificacaoESentimento(BaseModel):
    intencao: IntentType = Field(
        description="Categoria do ticket: SUPORTE_TECNICO, FINANCEIRO, REEMBOLSO ou RETENCAO."
    )
    sentimento: SentimentType = Field(
        description="Sentimento do cliente: POSITIVO, NEUTRO ou NEGATIVO."
    )
    confianca: float = Field(ge=0.0, le=1.0, description="Confiança estimada entre 0 e 1.")
    motivo: str = Field(description="Justificativa objetiva em uma frase.")
    exige_aprovacao_humana: bool = Field(
        description="True se houver ambiguidade crítica, risco legal/financeiro elevado ou solicitação sensível."
    )


class NotaRerank(BaseModel):
    score: float = Field(ge=0.0, le=10.0, description="Relevância de 0 a 10 para responder ao ticket.")
    motivo: str = Field(description="Motivo curto da nota.")


class TicketState(TypedDict):
    ticket_id: str
    assunto: str
    corpo_email: str
    guardrail_aprovado: bool
    ameaca_detectada: ThreatType
    motivo_guardrail: str
    texto_processado: str
    intencao: IntentType
    sentimento: SentimentType
    confianca: float
    motivo_classificacao: str
    documentos_recuperados: list[str]
    agente_responsavel: str
    resposta_sugerida: str
    requer_hitl: bool
    motivo_hitl: str
    decisao_humana: dict[str, Any] | None
    status_final: Literal["CONCLUIDO", "AGUARDANDO_APROVACAO_HUMANA", "BLOQUEADO"]


class NovoTicketRequest(BaseModel):
    ticket_id: str = Field(min_length=1)
    assunto: str = Field(min_length=1)
    corpo_email: str = Field(min_length=1)


class DecisaoHitlRequest(BaseModel):
    aprovado: bool
    observacao: str = ""
    resposta_editada: str | None = None
