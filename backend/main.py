from fastapi import FastAPI, Depends, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from sqlalchemy import text
from pydantic import BaseModel
from typing import Optional
import datetime
import httpx
import os
import json
import uuid
from dotenv import load_dotenv

load_dotenv()

from database import get_db, test_connection
from nlp_analysis import detect_patterns, suggest_faqs

app = FastAPI(title="Everwod API", version="1.0.0")

# CORS amplio — debe ir ANTES de cualquier otra cosa
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"detail": str(exc)},
        headers={"Access-Control-Allow-Origin": "*"},
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
        headers={"Access-Control-Allow-Origin": "*"},
    )

@app.get("/")
def root():
    return {"message": "Everwod API activa"}

@app.get("/health")
def health():
    result = test_connection()
    if result["status"] == "error":
        raise HTTPException(status_code=500, detail=result["message"])
    return result

@app.get("/stats")
def get_stats(db: Session = Depends(get_db)):
    tables = ["agents", "agent_chats", "chat_messages", "agent_faqs",
              "leads", "workspaces", "users"]
    return {t: db.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar() for t in tables}

@app.get("/agents")
def get_agents(db: Session = Depends(get_db)):
    rows = db.execute(text("SELECT id, name FROM agents LIMIT 100")).fetchall()
    return [{"id": r[0], "name": r[1]} for r in rows]

@app.get("/conversations")
def get_conversations(limit: int = 50, db: Session = Depends(get_db)):
    rows = db.execute(text("""
        SELECT ac.id, ac.workspace_id, ac.phone, ac.created_at, COUNT(cm.id) as message_count
        FROM agent_chats ac
        LEFT JOIN chat_messages cm ON cm.agent_chat_id = ac.id
        GROUP BY ac.id, ac.workspace_id, ac.phone, ac.created_at
        ORDER BY ac.created_at DESC LIMIT :limit
    """), {"limit": limit}).fetchall()
    return [{"chat_id": r[0], "workspace_id": r[1], "phone": r[2],
             "created_at": str(r[3]), "message_count": r[4]} for r in rows]

@app.get("/conversations/{chat_id}/messages")
def get_messages(chat_id: str, db: Session = Depends(get_db)):
    rows = db.execute(text("""
        SELECT id, message, message_type, created_at
        FROM chat_messages
        WHERE agent_chat_id = :chat_id
        ORDER BY created_at ASC
    """), {"chat_id": chat_id}).fetchall()
    return [{"id": r[0], "content": r[1], "role": r[2], "created_at": str(r[3])} for r in rows]

@app.get("/analysis/patterns")
def analyze_patterns(n_clusters: int = 5, db: Session = Depends(get_db)):
    rows = db.execute(text("""
        SELECT cm.message::jsonb->'content'->0->'text'->>'value' as texto
        FROM chat_messages cm
        WHERE cm.message_type = 'text'
        AND cm.message::jsonb->>'role' = 'user'
        AND cm.message IS NOT NULL
        AND LENGTH(cm.message::text) > 5
        ORDER BY cm.created_at DESC LIMIT 500
    """)).fetchall()
    messages = [r[0] for r in rows if r[0] and len(r[0]) > 5]

    if len(messages) < 2:
        return {"error": "No hay suficientes mensajes para analizar", "count": len(messages)}

    clusters = detect_patterns(messages, n_clusters=n_clusters)
    return {
        "total_messages_analyzed": len(messages),
        "clusters_found": len(clusters),
        "patterns": clusters,
        "suggested_faqs": suggest_faqs(clusters)
    }

# ── IA: Generar múltiples FAQs (una por patrón) ───────────────────────────────
@app.post("/ai/generate-faq")
async def generate_faq_ai(db: Session = Depends(get_db)):
    rows = db.execute(text("""
        SELECT cm.message::jsonb->'content'->0->'text'->>'value' as texto
        FROM chat_messages cm
        WHERE cm.message_type = 'text'
        AND cm.message::jsonb->>'role' = 'user'
        AND cm.message IS NOT NULL
        AND LENGTH(cm.message::text) > 5
        ORDER BY cm.created_at DESC LIMIT 500
    """)).fetchall()
    messages = [r[0] for r in rows if r[0] and len(r[0]) > 5]

    if len(messages) < 2:
        raise HTTPException(status_code=400, detail="No hay suficientes mensajes")

    clusters = detect_patterns(messages, n_clusters=5)

    top_patterns = "\n".join([
        f"Patron {i+1} ({c['count']} mensajes): {c['representative_question']}"
        for i, c in enumerate(clusters[:5])
    ])

    prompt = f"""Eres un experto en atencion al cliente. Analiza estos patrones de mensajes repetitivos de clientes de WhatsApp y genera UNA pregunta frecuente (FAQ) con su respuesta profesional y util por cada patron detectado.

Patrones detectados:
{top_patterns}

Responde UNICAMENTE en este formato JSON exacto, sin texto extra, sin backticks, sin explicaciones:
[
  {{
    "question": "Pregunta del patron 1?",
    "answer": "Respuesta completa y util del patron 1."
  }},
  {{
    "question": "Pregunta del patron 2?",
    "answer": "Respuesta completa y util del patron 2."
  }}
]"""

    groq_key = os.getenv("GROQ_API_KEY", "")
    if not groq_key:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY no configurada en .env")

    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {groq_key}"
                },
                json={
                    "model": "llama-3.1-8b-instant",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 2000,
                    "temperature": 0.3
                },
                timeout=30.0
            )

        data = response.json()

        if "choices" not in data:
            raise HTTPException(status_code=500, detail=f"Groq error: {data}")

        raw    = data["choices"][0]["message"]["content"]
        clean  = raw.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(clean)

        if isinstance(parsed, dict):
            parsed = [parsed]

        return {"faqs": parsed}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error con la IA: {str(e)}")

# ── FAQs ──────────────────────────────────────────────────────────────────────
@app.get("/faqs")
def get_faqs(db: Session = Depends(get_db)):
    rows = db.execute(text("""
        SELECT id, agent_id, question, answer, created_at
        FROM agent_faqs
        WHERE deleted_at IS NULL
        ORDER BY created_at DESC
    """)).fetchall()
    return [{"id": r[0], "agent_id": r[1], "question": r[2],
             "answer": r[3], "created_at": str(r[4])} for r in rows]

class FaqCreate(BaseModel):
    agent_id: str
    question: str
    answer: str

class FaqUpdate(BaseModel):
    answer: Optional[str] = None

@app.post("/faqs")
def create_faq(faq: FaqCreate, db: Session = Depends(get_db)):
    try:
        new_id = str(uuid.uuid4())
        db.execute(text("""
            INSERT INTO agent_faqs (id, agent_id, question, answer, created_at, updated_at)
            VALUES (:id, :a, :q, :ans, :now, :now)
        """), {
            "id": new_id,
            "a": faq.agent_id,
            "q": faq.question,
            "ans": faq.answer,
            "now": datetime.datetime.utcnow()
        })
        db.commit()
        return {"message": "FAQ creada", "id": new_id}
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Error al crear FAQ: {str(e)}")

@app.patch("/faqs/{faq_id}")
def update_faq(faq_id: str, data: FaqUpdate, db: Session = Depends(get_db)):
    if data.answer is not None:
        db.execute(text("""
            UPDATE agent_faqs SET answer = :answer, updated_at = :now
            WHERE id = :faq_id
        """), {"answer": data.answer, "now": datetime.datetime.utcnow(), "faq_id": faq_id})
        db.commit()
    return {"message": "FAQ actualizada"}

@app.delete("/faqs/{faq_id}")
def delete_faq(faq_id: str, db: Session = Depends(get_db)):
    db.execute(text("""
        UPDATE agent_faqs SET deleted_at = :now WHERE id = :id
    """), {"now": datetime.datetime.utcnow(), "id": faq_id})
    db.commit()
    return {"message": "FAQ eliminada"}

@app.get("/leads")
def get_leads(limit: int = 50, db: Session = Depends(get_db)):
    rows = db.execute(text(
        "SELECT id, name, phone FROM leads LIMIT :limit"), {"limit": limit}).fetchall()
    return [{"id": r[0], "name": r[1], "phone": r[2]} for r in rows]