'''
    Configurações do sistema de atendimento automatizado.
    Este módulo contém constantes e tipos literais usados em todo o sistema, incluindo modelos LLM, diretórios de armazenamento e tipos de intenção, sentimento e ameaça.


'''
from pathlib import Path
from typing import Literal

BASE_DIR = Path(__file__).resolve().parent

MODEL_CLASSIFIER = "gemma4:e4b"
MODEL_AGENT = "gemma4:e4b"
MODEL_GUARDRAIL = "gemma4:e4b"
MODEL_EMBEDDINGS = "nomic-embed-text:latest"

CHROMA_DIR = str(BASE_DIR / "chroma_tickets_db")
CHROMA_COLLECTION = "politicas_e_runbooks"

SQLITE_CHECKPOINT_PATH = str(BASE_DIR / "checkpoints.sqlite")
SQLITE_QUEUE_PATH = str(BASE_DIR / "hitl_fila.sqlite")

TOP_K_RETRIEVAL = 4
TOP_K_RERANK = 2

IntentType = Literal["SUPORTE_TECNICO", "FINANCEIRO", "REEMBOLSO", "RETENCAO"]
SentimentType = Literal["POSITIVO", "NEUTRO", "NEGATIVO"]
ThreatType = Literal["NENHUMA", "PII", "PROMPT_INJECTION", "JAILBREAK"]

INTENTS: list[IntentType] = [
    "SUPORTE_TECNICO",
    "FINANCEIRO",
    "REEMBOLSO",
    "RETENCAO",
]
