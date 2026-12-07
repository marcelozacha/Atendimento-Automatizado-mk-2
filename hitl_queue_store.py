'''
    Armazena e gerencia a fila de solicitações para aprovação humana (HITL).
    
'''

from datetime import datetime, timezone
import aiosqlite
from config import SQLITE_QUEUE_PATH


def _agora_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


async def inicializar_fila_hitl() -> None:
    async with aiosqlite.connect(SQLITE_QUEUE_PATH) as db:
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS hitl_fila (
                thread_id TEXT PRIMARY KEY,
                ticket_id TEXT NOT NULL,
                assunto TEXT NOT NULL,
                corpo_email TEXT NOT NULL,
                intencao TEXT NOT NULL,
                sentimento TEXT NOT NULL,
                agente_responsavel TEXT NOT NULL,
                motivo_hitl TEXT NOT NULL,
                resposta_sugerida TEXT NOT NULL,
                status TEXT NOT NULL,
                observacao_humana TEXT DEFAULT '',
                criado_em TEXT NOT NULL,
                atualizado_em TEXT NOT NULL
            )
            """
        )
        await db.commit()


async def salvar_pendente_hitl(
    *,
    thread_id: str,
    ticket_id: str,
    assunto: str,
    corpo_email: str,
    intencao: str,
    sentimento: str,
    agente_responsavel: str,
    motivo_hitl: str,
    resposta_sugerida: str,
) -> None:
    agora = _agora_iso()
    async with aiosqlite.connect(SQLITE_QUEUE_PATH) as db:
        await db.execute(
            """
            INSERT INTO hitl_fila (
                thread_id, ticket_id, assunto, corpo_email, intencao, sentimento,
                agente_responsavel, motivo_hitl, resposta_sugerida, status,
                observacao_humana, criado_em, atualizado_em
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDENTE', '', ?, ?)
            ON CONFLICT(thread_id) DO UPDATE SET
                intencao = excluded.intencao,
                sentimento = excluded.sentimento,
                agente_responsavel = excluded.agente_responsavel,
                motivo_hitl = excluded.motivo_hitl,
                resposta_sugerida = excluded.resposta_sugerida,
                status = 'PENDENTE',
                atualizado_em = excluded.atualizado_em
            """,
            (
                thread_id,
                ticket_id,
                assunto,
                corpo_email,
                intencao,
                sentimento,
                agente_responsavel,
                motivo_hitl,
                resposta_sugerida,
                agora,
                agora,
            ),
        )
        await db.commit()


async def atualizar_decisao_hitl(
    *,
    thread_id: str,
    aprovado: bool,
    observacao: str,
    resposta_final: str,
) -> None:
    novo_status = "APROVADO" if aprovado else "REPROVADO"
    agora = _agora_iso()
    async with aiosqlite.connect(SQLITE_QUEUE_PATH) as db:
        await db.execute(
            """
            UPDATE hitl_fila
            SET status = ?,
                observacao_humana = ?,
                resposta_sugerida = ?,
                atualizado_em = ?
            WHERE thread_id = ?
            """,
            (novo_status, observacao, resposta_final, agora, thread_id),
        )
        await db.commit()


async def listar_tickets_fila(status: str | None = None) -> list[dict]:
    async with aiosqlite.connect(SQLITE_QUEUE_PATH) as db:
        db.row_factory = aiosqlite.Row
        if status:
            cursor = await db.execute(
                "SELECT * FROM hitl_fila WHERE status = ? ORDER BY atualizado_em DESC",
                (status,),
            )
        else:
            cursor = await db.execute(
                "SELECT * FROM hitl_fila ORDER BY atualizado_em DESC"
            )
        rows = await cursor.fetchall()
        return [dict(r) for r in rows]
