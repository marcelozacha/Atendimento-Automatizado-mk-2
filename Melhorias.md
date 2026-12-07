Para levar o HITL (`interrupt` + `Command(resume=...)`) para produção, o `MemorySaver` não serve porque o estado vive apenas na RAM do processo — se o servidor reiniciar, o worker reciclar ou houver múltiplas instâncias/workers, o ticket pausado se perde.

Em produção, o padrão do LangGraph é **`PostgresSaver`** (ou **`AsyncPostgresSaver`** para APIs assíncronas como FastAPI). O **`SqliteSaver`** também existe, mas é indicado para testes locais ou utilitários leves.

### O que muda na prática com `PostgresSaver`

1. **Criação das tabelas uma única vez (`checkpointer.setup()`)**: na primeira execução contra o banco, é preciso rodar `.setup()` para criar as tabelas internas de checkpoints e writes. Em produção, prefira rodar isso em migração/startup controlado em vez de a cada requisição.
2. **Pool de conexões e ciclo de vida**: em vez de abrir conexão avulsa por chamada ou usar context manager efêmero dentro do request, usa-se um pool (`psycopg_pool.ConnectionPool` ou `AsyncConnectionPool`) com `autocommit=True` e `row_factory=dict_row`.
3. **Continuidade entre processos / endpoints**: o `thread_id` (ex.: `ticket-TCK-004`) vira a chave de retomada. Um endpoint cria/pausa o ticket no `interrupt`, e outro endpoint ou worker chama `app.invoke(Command(resume=...), config={"configurable": {"thread_id": ...}})` horas ou dias depois.
4. **Segurança e dados sensíveis (LGPD / payloads de reembolso)**: como o estado do grafo (incluindo mensagens, motivos de HITL e dados do ticket) fica persistido no Postgres, vale avaliar `EncryptedSerializer` para dados sensíveis e restringir desserialização via `LANGGRAPH_STRICT_MSGPACK=true` ou `allowed_msgpack_modules`.

---

### Atualização em `config.py`

```python
import os

# ... demais configurações existentes ...

POSTGRES_URI = os.getenv(
    "POSTGRES_URI",
    "postgresql://postgres:postgres@localhost:5432/tickets_db",
)
```

---

### Atualização em `hitl_graph.py` com `PostgresSaver` e pool

Instale os pacotes necessários:

```bash
pip install -U langgraph-checkpoint-postgres "psycopg[binary,pool]"
```

Exemplo síncrono pronto para o seu fluxo atual (com `ConnectionPool` e `PostgresSaver`):

```python
from contextlib import contextmanager
from typing import Iterator, Literal

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from agents import (
    no_agente_financeiro,
    no_agente_reembolso,
    no_agente_retencao,
    no_agente_suporte,
    no_classificar_e_analisar_sentimento,
)
from config import POSTGRES_URI
from guardrails import aplicar_guardrail
from rag_chroma import rag_service
from schemas import TicketState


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


@contextmanager
def abrir_grafo_producao(rodar_setup: bool = False):
    """Gerencia o pool Postgres e entrega o grafo compilado com PostgresSaver."""
    pool = ConnectionPool(
        conninfo=POSTGRES_URI,
        min_size=1,
        max_size=10,
        kwargs={"autocommit": True, "row_factory": dict_row},
    )
    try:
        checkpointer = PostgresSaver(pool)
        if rodar_setup:
            checkpointer.setup()
        grafo = _montar_state_graph().compile(checkpointer=checkpointer)
        yield grafo, checkpointer
    finally:
        pool.close()
```

*(Mantenha `no_guardrail`, `rota_pos_guardrail`, `no_rag_hibrido`, `rota_agente` e `no_hitl_aprovacao` exatamente como estão no seu `hitl_graph.py`.)*

---

### Como pausar e retomar um reembolso em execuções separadas

Na **Execução 1** (o grafo roda até o `interrupt` no nó `hitl` e fica aguardando no Postgres):

```python
from hitl_graph import abrir_grafo_producao

thread_id = "ticket-RMB-2026-001"
config = {"configurable": {"thread_id": thread_id}}

with abrir_grafo_producao(rodar_setup=True) as (app, _):
    app.invoke(
        {
            "ticket_id": "RMB-2026-001",
            "assunto": "Reembolso de assinatura",
            "corpo_email": "Renovou hoje e quero o estorno no cartão.",
            "guardrail_aprovado": True,
            "ameaca_detectada": "NENHUMA",
            "motivo_guardrail": "",
            "texto_processado": "",
            "intencao": "REEMBOLSO",
            "sentimento": "NEGATIVO",
            "confianca": 0.95,
            "motivo_classificacao": "",
            "documentos_recuperados": [],
            "agente_responsavel": "",
            "resposta_sugerida": "",
            "requer_hitl": True,
            "motivo_hitl": "Reembolso exige aprovação humana.",
            "decisao_humana": None,
            "status_final": "CONCLUIDO",
        },
        config=config,
    )

    snapshot = app.get_state(config)
    print("Nós pendentes:", snapshot.next)  # ('hitl',)
    print("Dados para aprovação:", snapshot.tasks[0].interrupts[0].value)
```

Na **Execução 2** (em outro processo, requisição ou worker, usando o mesmo `thread_id`):

```python
from langgraph.types import Command
from hitl_graph import abrir_grafo_producao

thread_id = "ticket-RMB-2026-001"
config = {"configurable": {"thread_id": thread_id}}

with abrir_grafo_producao(rodar_setup=False) as (app, _):
    estado_final = app.invoke(
        Command(resume={"aprovado": True, "observacao": "Aprovado pelo financeiro"}),
        config=config,
    )
    print("Status final:", estado_final["status_final"])
    print("Decisão humana:", estado_final["decisao_humana"])
```

### Checklist rápido para produção

* **Não use `MemorySaver` fora de testes unitários**.
* **Separe `setup()` da hot-path de requisições**: rode `checkpointer.setup()` na inicialização da aplicação/migração, não a cada ticket.
* **Padronize `thread_id` por ticket/caso**: evite colisão de estados usando um identificador único estável (ex.: `f"ticket-{ticket_id}"`).
* **Atenção a async vs. sync**: se for expor em FastAPI com rotas `async def`, use `AsyncPostgresSaver` e `AsyncConnectionPool` com `await app.ainvoke(...)`.



- adaptar para FastAPI assincrono com AsyncPostgresSaver
- Configurar criptografia e segurança no checkpointer
- expor fila de tickets pendentes de HITL