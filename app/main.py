from fastapi import FastAPI
from app.api.routes import upload, chat, session, eval as eval_router

app = FastAPI(title="DocuGPT", version="1.0.0")

app.include_router(session.router, prefix="/sessions", tags=["sessions"])
app.include_router(upload.router, prefix="/documents", tags=["documents"])
app.include_router(chat.router, prefix="/chat", tags=["chat"])
app.include_router(eval_router.router, prefix="/eval", tags=["eval"])


@app.get("/health")
async def health():
    return {"status": "ok"}
