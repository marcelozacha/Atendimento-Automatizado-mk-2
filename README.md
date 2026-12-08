![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3%2B-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent%20%26%20HITL-FF4B4B?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-Async%20API-009688?style=flat-square&logo=fastapi&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-000000?style=flat-square&logo=ollama&logoColor=white)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-Chroma%20%2B%20BM25-FF9900?style=flat-square)
![SQLite](https://img.shields.io/badge/Persistence-SQLite%20%2B%20Chroma-003B57?style=flat-square)
![Pydantic](https://img.shields.io/badge/Structured%20Output-Pydantic%20v2-E92063?style=flat-square&logo=pydantic&logoColor=white)
![Guardrails](https://img.shields.io/badge/Guardrails-PII%20%7C%20Injection%20%7C%20Jailbreak-2EA043?style=flat-square)
![Evaluation](https://img.shields.io/badge/Eval-Precision%20%7C%20Recall%20%7C%20F1-8A2BE2?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Metrics%20%26%20Eval-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)

---

# Sistema Multi-Agente de Triagem, RAG Híbrido e Atendimento com HITL MK2

Este projeto implementa um **pipeline multi-agente local para triagem, classificação, resposta e supervisão humana de tickets de atendimento**, utilizando **LangGraph**, **LangChain**, **ChromaDB**, **SQLite** (`AsyncSqliteSaver`), **FastAPI** e o modelo open-weights **`gemma4:e4b`** executado localmente via **Ollama**.

A solução evoluiu de um classificador simples em script único para uma arquitetura modular em Python, com saídas estruturadas via Pydantic, recuperação híbrida com rerank, guardrails de segurança, fila persistente de aprovação humana (**HITL**), edição de resposta pelo analista e avaliação empírica com métricas de classificação.

---

## Principais Capacidades

* **Camada de Guardrails (`guardrails.py`)**: Inspeção prévia combinando mascaramento determinístico de **PII** (CPF, e-mail, telefone, cartão) e análise semântica estruturada via `gemma4:e4b` para detectar e bloquear **Prompt Injection** e **Jailbreak** antes do processamento pelos agentes.
* **Classificação de Intenção e Análise de Sentimento (`agents.py`)**: Classificação estruturada em **`SUPORTE_TECNICO`**, **`FINANCEIRO`**, **`REEMBOLSO`** e **`RETENCAO`**, junto com análise de sentimento (**`POSITIVO`**, **`NEUTRO`**, **`NEGATIVO`**), score de confiança e sinalização de necessidade de aprovação humana.
* **RAG Híbrido com Rerank (`rag_chroma.py`)**: Recuperação de políticas internas e runbooks combinando busca vetorial (**ChromaDB**) e busca lexical (**BM25**) via **Reciprocal Rank Fusion (RRF)**, seguida de reordenação (**Rerank**) com `gemma4:e4b` e recorte dos `top_k` trechos mais relevantes.
* **Agentes Especialistas e Toolkit (`tools_toolkit.py`, `agents.py`)**: Roteamento condicional para agentes dedicados com ferramentas (`@tool`) para consultar políticas/runbooks, verificar status de pedidos, preparar rascunhos de reembolso e registrar propostas de retenção.
* **Human-in-the-Loop Persistente em SQLite (`hitl_graph.py`, `hitl_queue_store.py`)**: Interrupção com `interrupt` e persistência assíncrona via `AsyncSqliteSaver` (`checkpoints.sqlite`) + tabela de fila (`hitl_fila.sqlite`) para **reembolsos** e solicitações sensíveis, permitindo aprovar, reprovar e **editar a resposta sugerida** antes da retomada com `Command(resume=...)`.
* **API Assíncrona e Tela de Aprovação (`api.py`)**: Endpoints assíncronos em **FastAPI** (`/tickets`, `/hitl/pendentes`, `/hitl/historico`, `/hitl/{thread_id}/decidir`) e interface web em `/` para testar tickets, revisar a fila HITL, editar respostas e concluir atendimentos.
* **Avaliação com Casos Ambíguos e Métricas (`avaliacao.py`)**: Conjunto de 20 cenários de e-mail (casos diretos, reembolsos, tickets ambíguos e tentativas de ataque) calculando **Acurácia**, **Precision**, **Recall** e **F1-Score**.

---

## Estrutura do Projeto

```text
ticket_multiagent/
├── config.py             # Modelos Ollama, caminhos SQLite/Chroma, top_k e tipos literais
├── schemas.py            # Schemas Pydantic e TicketState do LangGraph
├── guardrails.py         # Sanitização de PII e detecção de Prompt Injection / Jailbreak
├── rag_chroma.py         # RAG híbrido (Chroma + BM25 + RRF) com Rerank e top_k
├── tools_toolkit.py      # Ferramentas (@tool) usadas pelos agentes especialistas
├── agents.py             # Classificador + sentimento e agentes de Suporte, Financeiro, Reembolso e Retenção
├── hitl_graph.py         # Grafo LangGraph assíncrono com AsyncSqliteSaver e interrupt HITL
├── hitl_queue_store.py   # Persistência assíncrona da fila pendente e histórico em SQLite
├── api.py                # API FastAPI assíncrona + tela web de aprovação e edição HITL
├── avaliacao.py          # Avaliação com 20 e-mails, casos ambíguos e métricas (scikit-learn)
└── main.py               # Execução da avaliação e demonstração do fluxo HITL
```

---

## Instalação e Configuração

1. **Instale e inicie o Ollama**, garantindo o modelo `gemma4:e4b` disponível localmente:

```bash
ollama pull gemma4:e4b
```

2. **Instale as dependências Python** (usando `uv` ou `pip`):

```bash
uv add fastapi uvicorn langgraph langgraph-checkpoint-sqlite aiosqlite langchain langchain-ollama langchain-chroma chromadb pydantic rank-bm25 scikit-learn
```

*(Alternativa com `pip`:)*

```bash
pip install -U fastapi uvicorn langgraph langgraph-checkpoint-sqlite aiosqlite langchain langchain-ollama langchain-chroma chromadb pydantic rank-bm25 scikit-learn
```

---

## Como Executar

### 1. API FastAPI + Fila HITL + Tela Web (`SQLite`)

```bash
uvicorn api:app --reload
```

Acesse `[http://127.0.0.1:8000](http://127.0.0.1:8000)` no navegador para:
* Enviar novos tickets de teste (ex.: solicitações de reembolso).
* Visualizar a **Fila Pendente de HITL** alimentada pelo SQLite.
* Editar a **resposta sugerida** no campo editável, adicionar observação e **Aprovar e Enviar** ou **Reprovar**.
* Acompanhar o **Histórico Recente** com o status final e a decisão humana registrada.

### 2. Avaliação e Demonstração via Linha de Comando

```bash
uv run python main.py
```
uvicorn api:app --reload

---

## Arquitetura e Fluxos

### Fluxo Principal do Grafo (`guardrail` -> `classificador` -> `rag` -> `agentes` -> `hitl`)

```mermaid
flowchart TD
    START([START]) --> GUARDRAIL[guardrail: PII, Prompt Injection, Jailbreak]

    GUARDRAIL -->|guardrail_aprovado = False| BLOQUEADO([BLOQUEADO / END])
    GUARDRAIL -->|guardrail_aprovado = True| CLASSIFICAR[classificador: Intenção + Sentimento + Flag HITL]

    CLASSIFICAR --> RAG[rag: Busca Híbrida Chroma + BM25 + Rerank top_k]

    RAG -->|SUPORTE_TECNICO| SUP[AgenteSuporteTecnico]
    RAG -->|FINANCEIRO| FIN[AgenteFinanceiro]
    RAG -->|REEMBOLSO| RMB[AgenteReembolso]
    RAG -->|RETENCAO| RET[AgenteRetencao]

    SUP --> HITL[hitl: interrupt se requer_hitl = True]
    FIN --> HITL
    RMB --> HITL
    RET --> HITL

    HITL -->|Aprovado / Reprovado / Editado via Command resume| CONCLUIDO([CONCLUIDO / END])
```

### Visão Geral de Componentes, Agentes e Conhecimento

```mermaid
flowchart LR
    subgraph Entrada["Entrada & Avaliação"]
        EMAIL["E-mail de Ticket<br/>(Assunto + Corpo)"]
        EVAL["avaliacao.py<br/>(20 Tickets, Ambíguos,<br/>Precision/Recall/F1)"]
    end

    subgraph Seguranca["1. Guardrail (guardrails.py)"]
        REGEX["Regex PII & Padrões<br/>Injection / Jailbreak"]
        LLM_G["gemma4:e4b<br/>ResultadoGuardrail"]
        SANIT["Texto Sanitizado"]
    end

    subgraph Orquestracao["2. Orquestração LangGraph (hitl_graph.py)"]
        CLS["Classificador + Sentimento<br/>(POSITIVO / NEUTRO / NEGATIVO)"]
        ROUTER{"Roteador de<br/>Intenção"}
        HITL_NODE["Pausa HITL<br/>(AsyncSqliteSaver + interrupt)"]
        HUMANO(("Analista / Gestor<br/>Aprova, Edita ou Reprova"))
    end

    subgraph Agentes["3. Agentes Especialistas & Toolkit"]
        AG_SUP["AgenteSuporteTecnico"]
        AG_FIN["AgenteFinanceiro"]
        AG_RMB["AgenteReembolso"]
        AG_RET["AgenteRetencao"]
        TOOLS["tools_toolkit.py<br/>buscar_politica_rag, consultar_pedido_mock,<br/>preparar_solicitacao_reembolso, registrar_proposta_retencao"]
    end

    subgraph Conhecimento["4. RAG Híbrido (rag_chroma.py)"]
        CHROMA[("Chroma DB<br/>Busca Vetorial")]
        BM25["BM25Okapi<br/>Busca Lexical"]
        RRF["Fusão RRF + Rerank<br/>(gemma4:e4b -> top_k)"]
    end

    EMAIL --> REGEX
    EVAL --> EMAIL
    REGEX --> LLM_G
    LLM_G -->|Seguro| SANIT
    LLM_G -->|Ameaça| BLOQ["Status: BLOQUEADO"]

    SANIT --> CLS
    CLS --> ROUTER
    ROUTER -->|SUPORTE_TECNICO| AG_SUP
    ROUTER -->|FINANCEIRO| AG_FIN
    ROUTER -->|REEMBOLSO| AG_RMB
    ROUTER -->|RETENCAO| AG_RET

    AG_SUP <--> TOOLS
    AG_FIN <--> TOOLS
    AG_RMB <--> TOOLS
    AG_RET <--> TOOLS

    TOOLS --> RRF
    CHROMA --> RRF
    BM25 --> RRF

    AG_SUP --> HITL_NODE
    AG_FIN --> HITL_NODE
    AG_RMB --> HITL_NODE
    AG_RET --> HITL_NODE

    HITL_NODE -->|Requer HITL| HUMANO
    HUMANO -->|Command resume| HITL_NODE
    HITL_NODE -->|Concluído| SAIDA["Resposta Final + Status"]
```

### Sequência de Pausa, Edição e Retomada HITL

```mermaid
sequenceDiagram
    autonumber
    actor Analista as Analista / Gestor
    participant API as FastAPI (api.py)
    participant Graph as app_grafo (LangGraph Async)
    participant Ckpt as AsyncSqliteSaver (checkpoints.sqlite)
    participant Queue as hitl_queue_store.py (hitl_fila.sqlite)
    participant HITL as Nó hitl_aprovacao

    API->>Graph: ainvoke(estado_inicial, config={thread_id})
    Graph->>HITL: Executa nó hitl com requer_hitl=True
    HITL->>Ckpt: Persiste checkpoint antes da interrupção
    HITL-->>Graph: interrupt({ticket_id, intencao, sentimento, motivo_hitl, resposta_sugerida})
    Graph-->>API: Retorna estado pausado
    API->>Queue: salvar_pendente_hitl(...) -> status PENDENTE

    Analista->>API: Acessa fila, edita resposta_sugerida e envia decisão
    API->>Graph: ainvoke(Command(resume={aprovado, observacao, resposta_editada}), config={thread_id})
    Graph->>Ckpt: Restaura estado do thread_id
    HITL->>HITL: Aplica resposta_editada (se informada) e anexa marcador HITL
    HITL-->>Graph: Estado final concluído
    Graph->>Ckpt: Persiste estado final
    API->>Queue: atualizar_decisao_hitl(...) -> status APROVADO / REPROVADO
    API-->>Analista: Retorna resposta final e status
```

### Pipeline de Recuperação Híbrida e Rerank (`rag_chroma.py`)

```mermaid
flowchart TD
    Q["Consulta do Ticket / Agente<br/>(Assunto + Texto Sanitizado)"] --> SPLIT{"Busca Híbrida<br/>(top_k = TOP_K_RETRIEVAL)"}

    subgraph Vetorial["Caminho 1: Busca Semântica"]
        EMB["OllamaEmbeddings (gemma4:e4b)"]
        CHROMA[("Chroma DB<br/>politicas_e_runbooks")]
        SIM["similarity_search(consulta, k)"]
        Q --> EMB --> CHROMA --> SIM
    end

    subgraph Lexical["Caminho 2: Busca Lexical"]
        TOK["_tokenizar(consulta)"]
        BM25["BM25Okapi.get_scores(tokens)"]
        TOPL["Top-k por score lexical"]
        Q --> TOK --> BM25 --> TOPL
    end

    SIM --> RRF["Fusão RRF (k_rrf = 60)<br/>score = sum(1 / (60 + rank))"]
    TOPL --> RRF

    RRF --> CAND["Candidatos Ordenados<br/>(até TOP_K_RETRIEVAL trechos)"]
    CAND --> LOOP["Para cada candidato"]

    LOOP --> RERANK["ChatOllama (gemma4:e4b, temp=0.0)<br/>with_structured_output(NotaRerank)"]
    RERANK --> SCORE["Nota de Relevância (0.0 a 10.0)<br/>+ [doc_id] e motivo"]

    SCORE --> SORT["Ordena por score decrescente"]
    SORT --> CUT["Seleciona TOP_K_RERANK (ex: top 3)"]
    CUT --> OUT["documentos_recuperados: list[str]<br/>Entregue ao Agente / Estado"]
```

<br>
<br>

# Telas

## Enviando Ticket de Teste

![alt text](image.png)


## Fila de tickets com sugestão de preenchimento e permite alterar

![alt text](image-2.png)