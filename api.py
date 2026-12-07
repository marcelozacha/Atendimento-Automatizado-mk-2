'''
    API para gerenciamento da fila de solicitações para aprovação humana (HITL).



'''
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from langgraph.types import Command

from hitl_graph import abrir_grafo_sqlite_async
from hitl_queue_store import (
    atualizar_decisao_hitl,
    inicializar_fila_hitl,
    listar_tickets_fila,
    salvar_pendente_hitl,
)
from schemas import DecisaoHitlRequest, NovoTicketRequest


@asynccontextmanager
async def lifespan(app: FastAPI):
    await inicializar_fila_hitl()
    async with abrir_grafo_sqlite_async() as (grafo, checkpointer):
        app.state.grafo = grafo
        app.state.checkpointer = checkpointer
        yield


app = FastAPI(title="Tickets Multi-Agente HITL (SQLite + FastAPI)", lifespan=lifespan)


@app.post("/tickets")
async def criar_e_processar_ticket(payload: NovoTicketRequest) -> dict:
    thread_id = f"ticket-{payload.ticket_id}"
    config = {"configurable": {"thread_id": thread_id}}

    estado_inicial = {
        "ticket_id": payload.ticket_id,
        "assunto": payload.assunto,
        "corpo_email": payload.corpo_email,
        "guardrail_aprovado": True,
        "ameaca_detectada": "NENHUMA",
        "motivo_guardrail": "",
        "texto_processado": payload.corpo_email,
        "intencao": "SUPORTE_TECNICO",
        "sentimento": "NEUTRO",
        "confianca": 0.0,
        "motivo_classificacao": "",
        "documentos_recuperados": [],
        "agente_responsavel": "",
        "resposta_sugerida": "",
        "requer_hitl": False,
        "motivo_hitl": "",
        "decisao_humana": None,
        "status_final": "CONCLUIDO",
    }

    grafo = app.state.grafo
    resultado = await grafo.ainvoke(estado_inicial, config=config)
    snapshot = await grafo.aget_state(config)

    if snapshot.next and "hitl" in snapshot.next:
        await salvar_pendente_hitl(
            thread_id=thread_id,
            ticket_id=resultado["ticket_id"],
            assunto=resultado["assunto"],
            corpo_email=resultado["corpo_email"],
            intencao=resultado["intencao"],
            sentimento=resultado["sentimento"],
            agente_responsavel=resultado["agente_responsavel"],
            motivo_hitl=resultado["motivo_hitl"],
            resposta_sugerida=resultado["resposta_sugerida"],
        )
        return {
            "thread_id": thread_id,
            "status": "AGUARDANDO_APROVACAO_HUMANA",
            "intencao": resultado["intencao"],
            "sentimento": resultado["sentimento"],
            "motivo_hitl": resultado["motivo_hitl"],
            "resposta_sugerida": resultado["resposta_sugerida"],
        }

    return {
        "thread_id": thread_id,
        "status": resultado["status_final"],
        "intencao": resultado.get("intencao"),
        "sentimento": resultado.get("sentimento"),
        "resposta_sugerida": resultado.get("resposta_sugerida"),
    }


@app.get("/hitl/pendentes")
async def get_hitl_pendentes() -> list[dict]:
    return await listar_tickets_fila(status="PENDENTE")


@app.get("/hitl/historico")
async def get_hitl_historico() -> list[dict]:
    return await listar_tickets_fila(status=None)


@app.post("/hitl/{thread_id}/decidir")
async def decidir_hitl(thread_id: str, decisao: DecisaoHitlRequest) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    grafo = app.state.grafo
    snapshot = await grafo.aget_state(config)

    if not snapshot.next or "hitl" not in snapshot.next:
        raise HTTPException(
            status_code=404,
            detail=f"Thread '{thread_id}' não está pausada em HITL.",
        )

    estado_final = await grafo.ainvoke(
        Command(
            resume={
                "aprovado": decisao.aprovado,
                "observacao": decisao.observacao,
                "resposta_editada": decisao.resposta_editada,
            }
        ),
        config=config,
    )

    resposta_final = estado_final["resposta_sugerida"]
    obs_final = decisao.observacao
    if estado_final.get("decisao_humana", {}).get("editada_pelo_analista"):
        obs_final = f"{obs_final} [Resposta editada pelo analista]".strip()

    await atualizar_decisao_hitl(
        thread_id=thread_id,
        aprovado=decisao.aprovado,
        observacao=obs_final,
        resposta_final=resposta_final,
    )

    return {
        "thread_id": thread_id,
        "status": "APROVADO" if decisao.aprovado else "REPROVADO",
        "decisao_humana": estado_final.get("decisao_humana"),
        "resposta_final": resposta_final,
    }


@app.get("/", response_class=HTMLResponse)
async def tela_hitl() -> str:
    return """
<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Fila HITL - Aprovação de Tickets</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 24px; background: #f5f6f8; color: #1f2937; }
    h1, h2 { margin-top: 0; }
    .grid { display: grid; grid-template-columns: 1fr 2fr; gap: 20px; align-items: start; }
    .card { background: #fff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 16px; margin-bottom: 14px; }
    label { display: block; font-size: 13px; font-weight: bold; margin-top: 10px; }
    input, textarea { width: 100%; box-sizing: border-box; padding: 8px; margin-top: 4px; border: 1px solid #d1d5db; border-radius: 6px; font-family: inherit; }
    textarea.resposta-edit { min-height: 130px; background: #fff; font-size: 13px; }
    button { cursor: pointer; padding: 8px 14px; border: none; border-radius: 6px; font-weight: bold; margin-top: 10px; }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    .btn-primary { background: #2563eb; color: #fff; }
    .btn-secondary { background: #4b5563; color: #fff; margin-left: 8px; }
    .btn-approve { background: #16a34a; color: #fff; margin-right: 8px; }
    .btn-reject { background: #dc2626; color: #fff; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; background: #fef3c7; color: #92400e; font-weight: bold; }
    pre { white-space: pre-wrap; background: #f9fafb; padding: 10px; border-radius: 6px; border: 1px solid #e5e7eb; font-size: 13px; }
    .status-banner { display: none; padding: 10px 14px; border-radius: 6px; margin-bottom: 14px; font-size: 14px; font-weight: bold; }
    .status-loading { display: block; background: #dbeafe; color: #1e3a8a; border: 1px solid #93c5fd; }
    .status-ok { display: block; background: #dcfce7; color: #166534; border: 1px solid #86efac; }
    .status-err { display: block; background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
    .spinner { display: inline-block; width: 12px; height: 12px; border: 2px solid currentColor; border-right-color: transparent; border-radius: 50%; animation: spin 0.8s linear infinite; vertical-align: middle; margin-right: 6px; }
    @keyframes spin { to { transform: rotate(360deg); } }
  </style>
</head>
<body>
  <h1>Central de Aprovação Humana (HITL)</h1>
  <div id="bannerStatus" class="status-banner"></div>

  <div class="grid">
    <div class="card">
      <h2>Novo Ticket de Teste</h2>
      <form id="formTicket">
        <label>ID do Ticket</label>
        <input id="ticket_id" value="RMB-901" required />
        <label>Assunto</label>
        <input id="assunto" value="Pedido de reembolso de renovação" required />
        <label>Mensagem do Cliente</label>
        <textarea id="corpo_email" rows="4" required>A renovação automática ocorreu hoje e quero pedir o reembolso do valor cobrado no cartão.</textarea>
        <button id="btnEnviar" class="btn-primary" type="submit">Enviar Ticket</button>
      </form>
      <div id="msgEnvio" style="margin-top:10px;font-size:13px;"></div>
    </div>

    <div>
      <div class="card">
        <h2>
          Fila Pendente de HITL
          <button id="btnAtualizar" class="btn-primary" onclick="carregarTudo(true)" style="float:right;margin-top:0;">Atualizar</button>
        </h2>
        <div id="filaPendentes">Carregando...</div>
      </div>
      <div class="card">
        <h2>Histórico Recente</h2>
        <div id="historico">Carregando...</div>
      </div>
    </div>
  </div>

  <script>
    const originaisPorThread = {};

    function setBanner(tipo, msg) {
      const el = document.getElementById('bannerStatus');
      if (!msg) {
        el.className = 'status-banner';
        el.innerHTML = '';
        return;
      }
      const cls = tipo === 'loading' ? 'status-loading' : (tipo === 'err' ? 'status-err' : 'status-ok');
      const spin = tipo === 'loading' ? '<span class="spinner"></span>' : '';
      el.className = `status-banner ${cls}`;
      el.innerHTML = `${spin}${escapeHtml(msg)}`;
    }

    function escapeHtml(str) {
      return String(str || '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
    }

    async function carregarTudo(mostrarFeedback = false) {
      const btnAtualizar = document.getElementById('btnAtualizar');
      btnAtualizar.disabled = true;
      if (mostrarFeedback) {
        setBanner('loading', 'Atualizando fila de pendências e histórico...');
      }

      try {
        const [respPend, respHist] = await Promise.all([
          fetch('/hitl/pendentes'),
          fetch('/hitl/historico')
        ]);

        if (!respPend.ok || !respHist.ok) {
          throw new Error('Falha ao consultar API de fila HITL.');
        }

        const pendentes = await respPend.json();
        const divPend = document.getElementById('filaPendentes');

        if (!pendentes.length) {
          divPend.innerHTML = '<p>Nenhum ticket pendente no momento.</p>';
        } else {
          divPend.innerHTML = pendentes.map(item => {
            originaisPorThread[item.thread_id] = item.resposta_sugerida;
            return `
              <div class="card" id="card-${escapeHtml(item.thread_id)}" style="background:#fffbeb;border-color:#fde68a;">
                <div>
                  <span class="badge">${escapeHtml(item.intencao)}</span>
                  <span class="badge" style="background:#e0e7ff;color:#1e40af;">${escapeHtml(item.sentimento)}</span>
                  <strong>${escapeHtml(item.ticket_id)}</strong> (${escapeHtml(item.thread_id)})
                </div>
                <p><strong>Assunto:</strong> ${escapeHtml(item.assunto)}</p>
                <p><strong>Motivo HITL:</strong> ${escapeHtml(item.motivo_hitl)}</p>
                <label for="resp-${escapeHtml(item.thread_id)}">Resposta Sugerida (editável antes de aprovar)</label>
                <textarea class="resposta-edit" id="resp-${escapeHtml(item.thread_id)}">${escapeHtml(item.resposta_sugerida)}</textarea>
                <label for="obs-${escapeHtml(item.thread_id)}">Observação do Analista</label>
                <input id="obs-${escapeHtml(item.thread_id)}" placeholder="Ex.: prazo validado, texto ajustado" />
                <button class="btn-approve" id="btn-ok-${escapeHtml(item.thread_id)}" onclick="decidir('${escapeHtml(item.thread_id)}', true)">Aprovar e Enviar</button>
                <button class="btn-reject" id="btn-no-${escapeHtml(item.thread_id)}" onclick="decidir('${escapeHtml(item.thread_id)}', false)">Reprovar</button>
                <button class="btn-secondary" onclick="restaurarOriginal('${escapeHtml(item.thread_id)}')">Restaurar Original</button>
                <div id="status-item-${escapeHtml(item.thread_id)}" style="margin-top:8px;font-size:13px;font-weight:bold;"></div>
              </div>
            `;
          }).join('');
        }

        const hist = await respHist.json();
        document.getElementById('historico').innerHTML = hist.slice(0, 10).map(h => `
          <div style="border-bottom:1px solid #e5e7eb;padding:10px 0;">
            <strong>${escapeHtml(h.ticket_id)}</strong> | <span>${escapeHtml(h.intencao)}</span> | <strong>${escapeHtml(h.status)}</strong>
            <div><small>${escapeHtml(h.observacao_humana || '')}</small></div>
            <pre>${escapeHtml(h.resposta_sugerida || '')}</pre>
          </div>
        `).join('') || '<p>Sem registros ainda.</p>';

        if (mostrarFeedback) {
          setBanner('ok', `Fila atualizada: ${pendentes.length} pendente(s), ${hist.length} no histórico.`);
        }
      } catch (err) {
        setBanner('err', `Erro ao atualizar fila: ${err.message || err}`);
      } finally {
        btnAtualizar.disabled = false;
      }
    }

    function restaurarOriginal(threadId) {
      const el = document.getElementById(`resp-${threadId}`);
      if (el && threadId in originaisPorThread) {
        el.value = originaisPorThread[threadId];
      }
    }

    async function decidir(threadId, aprovado) {
      const respEl = document.getElementById(`resp-${threadId}`);
      const obsEl = document.getElementById(`obs-${threadId}`);
      const btnOk = document.getElementById(`btn-ok-${threadId}`);
      const btnNo = document.getElementById(`btn-no-${threadId}`);
      const statusItem = document.getElementById(`status-item-${threadId}`);

      const respostaEditada = respEl ? respEl.value : null;
      const observacao = obsEl ? obsEl.value : '';

      if (btnOk) btnOk.disabled = true;
      if (btnNo) btnNo.disabled = true;
      if (statusItem) statusItem.innerHTML = '<span class="spinner"></span>Processando decisão e retomando grafo...';
      setBanner('loading', `Processando ${aprovado ? 'aprovação' : 'reprovação'} de ${threadId}...`);

      try {
        const resp = await fetch(`/hitl/${encodeURIComponent(threadId)}/decidir`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            aprovado,
            observacao,
            resposta_editada: respostaEditada
          })
        });
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.detail || 'Erro ao processar decisão');
        }
        setBanner('ok', `Ticket ${threadId} finalizado como ${data.status}.`);
        await carregarTudo(false);
      } catch (err) {
        if (btnOk) btnOk.disabled = false;
        if (btnNo) btnNo.disabled = false;
        if (statusItem) statusItem.innerText = `Erro: ${err.message || err}`;
        setBanner('err', `Falha na decisão de ${threadId}: ${err.message || err}`);
      }
    }

    document.getElementById('formTicket').addEventListener('submit', async (e) => {
      e.preventDefault();
      const btnEnviar = document.getElementById('btnEnviar');
      const msgEnvio = document.getElementById('msgEnvio');

      const body = {
        ticket_id: document.getElementById('ticket_id').value.trim(),
        assunto: document.getElementById('assunto').value.trim(),
        corpo_email: document.getElementById('corpo_email').value.trim()
      };

      btnEnviar.disabled = true;
      btnEnviar.innerHTML = '<span class="spinner"></span>Processando...';
      msgEnvio.innerHTML = '<span class="spinner"></span>Executando Guardrail, Classificação, RAG e Agente local (gemma4:e4b)...';
      setBanner('loading', `Enviando e processando ticket ${body.ticket_id} no pipeline multi-agente...`);

      try {
        const resp = await fetch('/tickets', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body)
        });
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.detail || 'Falha ao enviar ticket');
        }

        msgEnvio.innerText = `Concluído: ${data.status} | Intenção: ${data.intencao || '-'} | Sentimento: ${data.sentimento || '-'} (${data.thread_id})`;
        setBanner('ok', `Ticket ${body.ticket_id} processado: ${data.status}.`);
        await carregarTudo(false);
      } catch (err) {
        msgEnvio.innerText = `Erro: ${err.message || err}`;
        setBanner('err', `Erro ao enviar ticket: ${err.message || err}`);
      } finally {
        btnEnviar.disabled = false;
        btnEnviar.innerHTML = 'Enviar Ticket';
      }
    });

    carregarTudo(true);
  </script>
</body>
</html>
"""
