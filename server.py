#!/usr/bin/env python3
"""
FastAPI server for the AI Tutor.
Exposes GET / (web UI) and POST /api/chat endpoints.
"""

import os
import shutil
import tempfile
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, Form, Request, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from bot import get_tutor

# Load environment variables
load_dotenv()

app = FastAPI(title="AI Educational Tutor", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")


class ChatRequest(BaseModel):
    message: str
    language: str = "ar"


class ChatResponse(BaseModel):
    answer: str
    sources: list = []
    used_rag: bool = False
    error: str | None = None


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the web UI."""
    index_path = Path("static/index.html")
    if index_path.exists():
        return FileResponse(index_path)
    return HTMLResponse("<h1>AI Tutor - UI not found</h1><p>Run the scraper first to set up.</p>")


@app.post("/api/chat", response_model=ChatResponse)
async def chat(
    message: str = Form(...),
    language: str = Form("ar"),
    image: UploadFile | None = File(None)
):
    """
    Chat endpoint accepting message, language, and optional image.
    Returns AI tutor response with sources if RAG was used.
    """
    tutor = get_tutor()
    
    # Handle image upload
    image_path = None
    if image and image.filename:
        # Validate image type
        allowed_types = {"image/jpeg", "image/png", "image/webp", "image/gif"}
        if image.content_type not in allowed_types:
            raise HTTPException(status_code=400, detail="Invalid image type. Use JPEG, PNG, WebP, or GIF.")
        
        # Save to temp file
        suffix = Path(image.filename).suffix or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(image.file, tmp)
            image_path = tmp.name
    
    try:
        if image_path:
            result = tutor.answer_combined(message, image_path, language)
        else:
            result = tutor.answer_text_question(message, language)
        
        return ChatResponse(**result)
    finally:
        # Clean up temp image
        if image_path and os.path.exists(image_path):
            try:
                os.unlink(image_path)
            except:
                pass


@app.get("/api/health")
async def health():
    """Health check endpoint."""
    tutor = get_tutor()
    count = tutor.collection.count()
    return {
        "status": "ok",
        "chunks_in_db": count,
        "model": tutor.model
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)