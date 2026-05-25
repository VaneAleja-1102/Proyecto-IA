from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from sqlalchemy import text
from pydantic import BaseModel
from typing import Optional
import datetime

from database import get_db, test_connection
from nlp_analysis import detect_patterns, suggest_faqs

app = FastAPI(title="Everwod API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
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
    db.execute(text("""
        INSERT INTO agent_faqs (agent_id, question, answer, created_at, updated_at)
        VALUES (:a, :q, :ans, :now, :now)
    """), {"a": faq.agent_id, "q": faq.question,
           "ans": faq.answer, "now": datetime.datetime.utcnow()})
    db.commit()
    return {"message": "FAQ creada"}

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