"""
DUK RAG AI Tutor — Production FastAPI Service & Web Interface
==============================================================

Production-grade REST and Streaming API for the DUK Syllabus AI Tutor.
Includes embedded responsive Web UI with real-time SSE streaming.

Usage:
    uvicorn app:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import json
import asyncio
from pathlib import Path
from typing import List, Optional, AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from chatbot import (
    load_knowledge_base,
    retrieve_context,
    generate_answer,
    stream_answer,
    get_ollama_client,
    OLLAMA_MODEL,
    OLLAMA_HOST,
    EMBEDDING_MODEL,
    CROSS_ENCODER_MODEL,
    TOP_K,
    save_history,
)

# Global in-memory cache for models and indexes
rag_state = {
    "collection": None,
    "bm25_data": None,
    "cross_encoder": None,
    "chunk_count": 0,
    "ready": False,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-warm and initialize the knowledge base on startup."""
    print("⏳ [Startup] Loading DUK Knowledge Base (ChromaDB + BM25 + Cross-Encoder)...")
    try:
        collection, bm25_data, cross_encoder = load_knowledge_base()
        rag_state["collection"] = collection
        rag_state["bm25_data"] = bm25_data
        rag_state["cross_encoder"] = cross_encoder
        rag_state["chunk_count"] = collection.count()
        rag_state["ready"] = True
        print(f"✅ [Startup] Successfully loaded {rag_state['chunk_count']} knowledge chunks.")
    except Exception as e:
        print(f"❌ [Startup Error] Failed to load knowledge base: {e}")
        rag_state["ready"] = False

    # Check and ensure Ollama model is available
    async def ensure_model():
        client = get_ollama_client()
        try:
            client.show(OLLAMA_MODEL)
            print(f"✅ [Startup] Model '{OLLAMA_MODEL}' is ready in Ollama.")
        except Exception:
            print(f"📥 [Startup] Model '{OLLAMA_MODEL}' not found at {OLLAMA_HOST}. Initiating pull in background...")
            try:
                client.pull(OLLAMA_MODEL)
                print(f"✅ [Startup] Successfully pulled model '{OLLAMA_MODEL}'.")
            except Exception as pe:
                print(f"⚠️ [Startup] Could not auto-pull model: {pe}")

    asyncio.create_task(ensure_model())

    yield
    print("🛑 [Shutdown] Cleaning up resources.")


app = FastAPI(
    title="DUK AI Tutor API",
    description="Enterprise Hybrid RAG Assistant for Digital University Kerala",
    version="2.0.0",
    lifespan=lifespan,
)

# Enable CORS for cross-origin integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# REQUEST & RESPONSE SCHEMAS
# ============================================================

class ChatMessage(BaseModel):
    role: str = Field(..., description="Role: 'user' or 'assistant'")
    content: str = Field(..., description="Message text")


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Student's query or instruction")
    stream: bool = Field(default=True, description="Whether to stream response tokens via SSE")
    history: List[ChatMessage] = Field(default_factory=list, description="Recent conversation turns")
    filter_school: Optional[str] = Field(default=None, description="Optional school filter")
    filter_program: Optional[str] = Field(default=None, description="Optional program filter")


class ChatResponse(BaseModel):
    answer: str
    sources: List[dict]
    model: str


# ============================================================
# API ENDPOINTS
# ============================================================

@app.get("/health", summary="Healthcheck and system readiness probe")
def healthcheck():
    """Returns the operational status of the service, RAG engine, and Ollama."""
    ollama_ok = False
    try:
        get_ollama_client().show(OLLAMA_MODEL)
        ollama_ok = True
    except Exception:
        ollama_ok = False

    return {
        "status": "healthy" if (rag_state["ready"] and ollama_ok) else "degraded",
        "ready": rag_state["ready"],
        "knowledge_chunks": rag_state["chunk_count"],
        "ollama_connected": ollama_ok,
        "ollama_host": OLLAMA_HOST,
        "ollama_model": OLLAMA_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "cross_encoder": CROSS_ENCODER_MODEL,
    }


@app.get("/api/meta/programs", summary="List available schools and programs")
def get_programs():
    """Retrieve metadata tags for available schools and programs in the index."""
    if not rag_state["ready"]:
        raise HTTPException(status_code=503, detail="Knowledge base initializing")

    bm25_data = rag_state["bm25_data"]
    programs = set()
    schools = set()

    for meta in bm25_data.get("metadata", []):
        if meta.get("program"):
            programs.add(meta["program"])
        if meta.get("school"):
            schools.add(meta["school"])

    return {
        "schools": sorted(list(schools)),
        "programs": sorted(list(programs)),
    }


@app.post("/api/chat", summary="Chat with DUK AI Tutor")
async def chat_endpoint(req: ChatRequest):
    """Processes query using Hybrid RAG (Chroma + BM25 + RRF + Cross-Encoder) and generates tutor response."""
    if not rag_state["ready"]:
        raise HTTPException(status_code=503, detail="Knowledge base not ready. Ensure ingest.py has been run.")

    filter_dict = {}
    if req.filter_school:
        filter_dict["school"] = req.filter_school
    if req.filter_program:
        filter_dict["program"] = req.filter_program
    filter_meta = filter_dict if filter_dict else None

    # Step 1: Hybrid Retrieval with Reciprocal Rank Fusion & Cross-Encoder
    context, sources = retrieve_context(
        rag_state["collection"],
        rag_state["bm25_data"],
        rag_state["cross_encoder"],
        req.query,
        top_k=TOP_K,
        filter_metadata=filter_meta,
    )

    history_dicts = [{"role": m.role, "content": m.content} for m in req.history]

    # Step 2: Handle Streaming vs Non-Streaming
    if req.stream:
        async def event_generator() -> AsyncGenerator[str, None]:
            # Send sources payload first
            yield f"event: sources\ndata: {json.dumps(sources)}\n\n"
            
            full_response_parts = []
            # Stream Ollama tokens
            for token in stream_answer(req.query, context, history_dicts):
                full_response_parts.append(token)
                yield f"event: token\ndata: {json.dumps({'token': token})}\n\n"
                await asyncio.sleep(0.005) # Yield event loop
                
            full_answer = "".join(full_response_parts)
            try:
                save_history(req.query, full_answer)
            except Exception:
                pass
            yield f"event: done\ndata: {json.dumps({'done': True})}\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    else:
        answer = generate_answer(req.query, context, history_dicts)
        try:
            save_history(req.query, answer)
        except Exception:
            pass
        return ChatResponse(answer=answer, sources=sources, model=OLLAMA_MODEL)


# ============================================================
# EMBEDDED HIGH-AESTHETIC WEB UI
# ============================================================

WEB_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>DUK AI Tutor — Digital University Kerala</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">
  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
  <style>
    :root {
      --bg-primary: #0a0e17;
      --bg-secondary: #111827;
      --bg-surface: rgba(23, 32, 51, 0.7);
      --bg-card: rgba(30, 41, 59, 0.6);
      --border-color: rgba(255, 255, 255, 0.08);
      --border-focus: rgba(99, 102, 241, 0.5);
      --accent: #6366f1;
      --accent-hover: #4f46e5;
      --accent-gradient: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
      --accent-glow: rgba(99, 102, 241, 0.25);
      --text-primary: #f8fafc;
      --text-secondary: #94a3b8;
      --text-muted: #64748b;
      --success: #10b981;
      --warning: #f59e0b;
      --danger: #ef4444;
      --radius-sm: 8px;
      --radius-md: 14px;
      --radius-lg: 20px;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
      font-family: 'Plus Jakarta Sans', -apple-system, sans-serif;
    }

    body {
      background: var(--bg-primary);
      color: var(--text-primary);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      background-image: 
        radial-gradient(at 0% 0%, rgba(99, 102, 241, 0.12) 0px, transparent 50%),
        radial-gradient(at 100% 100%, rgba(168, 85, 247, 0.1) 0px, transparent 50%);
    }

    /* Header */
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 16px 28px;
      background: var(--bg-surface);
      backdrop-filter: blur(16px);
      border-bottom: 1px solid var(--border-color);
      z-index: 10;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 14px;
    }

    .brand-icon {
      width: 42px;
      height: 42px;
      border-radius: var(--radius-md);
      background: var(--accent-gradient);
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 20px;
      box-shadow: 0 0 20px var(--accent-glow);
    }

    .brand-info h1 {
      font-size: 1.15rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .badge-pro {
      font-size: 0.65rem;
      font-weight: 700;
      text-transform: uppercase;
      padding: 2px 7px;
      border-radius: 999px;
      background: var(--accent-gradient);
      color: #fff;
    }

    .brand-info p {
      font-size: 0.8rem;
      color: var(--text-secondary);
    }

    .header-actions {
      display: flex;
      align-items: center;
      gap: 14px;
    }

    .status-pill {
      display: flex;
      align-items: center;
      gap: 8px;
      background: rgba(16, 185, 129, 0.1);
      border: 1px solid rgba(16, 185, 129, 0.25);
      color: var(--success);
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 600;
    }

    .status-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--success);
      box-shadow: 0 0 8px var(--success);
      animation: pulse 2s infinite;
    }

    @keyframes pulse {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.5; transform: scale(0.85); }
    }

    /* Main Container */
    .app-layout {
      flex: 1;
      display: flex;
      max-width: 1400px;
      width: 100%;
      margin: 0 auto;
      height: calc(100vh - 75px);
      overflow: hidden;
    }

    /* Chat Area */
    .chat-section {
      flex: 1;
      display: flex;
      flex-direction: column;
      height: 100%;
      border-right: 1px solid var(--border-color);
      position: relative;
    }

    .messages-container {
      flex: 1;
      overflow-y: auto;
      padding: 24px 32px;
      display: flex;
      flex-direction: column;
      gap: 24px;
      scroll-behavior: smooth;
    }

    .message-row {
      display: flex;
      gap: 16px;
      max-width: 88%;
      animation: slideIn 0.25s ease-out;
    }

    @keyframes slideIn {
      from { opacity: 0; transform: translateY(8px); }
      to { opacity: 1; transform: translateY(0); }
    }

    .message-row.user {
      align-self: flex-end;
      flex-direction: row-reverse;
    }

    .message-row.assistant {
      align-self: flex-start;
    }

    .avatar {
      width: 38px;
      height: 38px;
      border-radius: var(--radius-sm);
      display: flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
      font-size: 16px;
    }

    .avatar.user-avatar {
      background: #2563eb;
      color: white;
    }

    .avatar.bot-avatar {
      background: var(--accent-gradient);
      color: white;
      box-shadow: 0 0 12px var(--accent-glow);
    }

    .bubble {
      padding: 16px 20px;
      border-radius: var(--radius-md);
      font-size: 0.95rem;
      line-height: 1.6;
      word-break: break-word;
    }

    .user .bubble {
      background: #3b82f6;
      color: #fff;
      border-bottom-right-radius: 4px;
    }

    .assistant .bubble {
      background: var(--bg-card);
      border: 1px solid var(--border-color);
      color: var(--text-primary);
      border-bottom-left-radius: 4px;
      box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
    }

    /* Markdown inside bubble */
    .bubble pre {
      background: #0f172a;
      padding: 12px 16px;
      border-radius: var(--radius-sm);
      overflow-x: auto;
      margin: 12px 0;
      border: 1px solid rgba(255, 255, 255, 0.05);
    }

    .bubble code {
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.85rem;
      background: rgba(255, 255, 255, 0.08);
      padding: 2px 6px;
      border-radius: 4px;
    }

    .bubble ul, .bubble ol {
      margin-left: 20px;
      margin-top: 8px;
      margin-bottom: 8px;
    }

    .bubble li {
      margin-bottom: 4px;
    }

    /* Sources list inside assistant */
    .source-chips {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 12px;
      padding-top: 10px;
      border-top: 1px solid rgba(255, 255, 255, 0.06);
    }

    .source-chip {
      font-size: 0.72rem;
      background: rgba(99, 102, 241, 0.12);
      border: 1px solid rgba(99, 102, 241, 0.3);
      color: #a5b4fc;
      padding: 4px 10px;
      border-radius: 6px;
      display: flex;
      align-items: center;
      gap: 6px;
    }

    /* Suggestions */
    .suggestions {
      display: flex;
      gap: 8px;
      overflow-x: auto;
      padding: 0 32px 14px 32px;
    }

    .suggest-btn {
      background: var(--bg-surface);
      border: 1px solid var(--border-color);
      color: var(--text-secondary);
      padding: 8px 14px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 500;
      cursor: pointer;
      white-space: nowrap;
      transition: all 0.2s ease;
    }

    .suggest-btn:hover {
      border-color: var(--accent);
      color: #fff;
      transform: translateY(-1px);
    }

    /* Input Bar */
    .input-section {
      padding: 16px 32px 24px 32px;
      background: var(--bg-surface);
      backdrop-filter: blur(12px);
      border-top: 1px solid var(--border-color);
    }

    .input-wrapper {
      display: flex;
      align-items: center;
      gap: 12px;
      background: var(--bg-secondary);
      border: 1px solid var(--border-color);
      border-radius: var(--radius-md);
      padding: 8px 14px;
      transition: border 0.2s ease;
    }

    .input-wrapper:focus-within {
      border-color: var(--accent);
      box-shadow: 0 0 16px var(--accent-glow);
    }

    .input-wrapper textarea {
      flex: 1;
      background: transparent;
      border: none;
      outline: none;
      color: var(--text-primary);
      font-size: 0.95rem;
      resize: none;
      max-height: 120px;
      height: 24px;
    }

    .send-btn {
      background: var(--accent-gradient);
      border: none;
      color: white;
      width: 38px;
      height: 38px;
      border-radius: var(--radius-sm);
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      transition: transform 0.15s ease;
      flex-shrink: 0;
    }

    .send-btn:hover {
      transform: scale(1.05);
    }

    .send-btn:disabled {
      opacity: 0.5;
      cursor: not-allowed;
      transform: none;
    }

    /* Sidebar Controls */
    .sidebar {
      width: 320px;
      background: var(--bg-surface);
      padding: 24px;
      display: flex;
      flex-direction: column;
      gap: 20px;
      overflow-y: auto;
    }

    .sidebar-section h3 {
      font-size: 0.82rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
      margin-bottom: 12px;
    }

    .filter-group {
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    .filter-label {
      font-size: 0.8rem;
      color: var(--text-secondary);
    }

    select {
      background: var(--bg-secondary);
      border: 1px solid var(--border-color);
      color: var(--text-primary);
      padding: 10px 12px;
      border-radius: var(--radius-sm);
      outline: none;
      font-size: 0.85rem;
      cursor: pointer;
    }

    select:focus {
      border-color: var(--accent);
    }

    .stats-card {
      background: var(--bg-card);
      border: 1px solid var(--border-color);
      border-radius: var(--radius-sm);
      padding: 14px;
      display: flex;
      flex-direction: column;
      gap: 8px;
      font-size: 0.8rem;
    }

    .stats-item {
      display: flex;
      justify-content: space-between;
      color: var(--text-secondary);
    }

    .stats-item strong {
      color: var(--text-primary);
    }

    @media (max-width: 900px) {
      .sidebar { display: none; }
      .app-layout { height: calc(100vh - 70px); }
      .messages-container { padding: 16px; }
      .input-section { padding: 12px 16px 18px 16px; }
    }
  </style>
</head>
<body>

  <header>
    <div class="brand">
      <div class="brand-icon">🎓</div>
      <div class="brand-info">
        <h1>DUK AI Tutor <span class="badge-pro">Hybrid RAG</span></h1>
        <p>Digital University Kerala — Intelligent Syllabus & Academic Mentor</p>
      </div>
    </div>
    <div class="header-actions">
      <div class="status-pill" id="statusPill">
        <div class="status-dot"></div>
        <span id="statusText">System Ready</span>
      </div>
    </div>
  </header>

  <div class="app-layout">
    <!-- Chat Section -->
    <div class="chat-section">
      <div class="messages-container" id="messagesContainer">
        <!-- Welcome Message -->
        <div class="message-row assistant">
          <div class="avatar bot-avatar">🤖</div>
          <div class="bubble">
            <p><strong>Hello! I am the DUK AI Tutor.</strong></p>
            <p>I have ingested the official syllabi across Digital University Kerala schools. I can both <strong>navigate your exact curriculum</strong> and <strong>teach the topics in depth</strong> with code, math, and practical explanations.</p>
            <p style="margin-top: 8px; font-size: 0.85rem; color: var(--text-secondary);">Ask me anything about your courses, credits, outcomes, or request a complete lecture on any syllabus topic!</p>
          </div>
        </div>
      </div>

      <!-- Quick Suggestions -->
      <div class="suggestions">
        <button class="suggest-btn" onclick="sendSuggestion('What are the course outcomes of Web Engineering?')">📋 Web Engineering Outcomes</button>
        <button class="suggest-btn" onclick="sendSuggestion('Teach me the first module of Web Engineering with code examples')">💻 Teach Web Eng Module 1</button>
        <button class="suggest-btn" onclick="sendSuggestion('Explain the credit split and syllabus for MSc Data Science')">📊 MSc Data Science Credits</button>
        <button class="suggest-btn" onclick="sendSuggestion('What electives are offered in Computer Science?')">🔍 CS Electives</button>
      </div>

      <!-- Input Bar -->
      <div class="input-section">
        <div class="input-wrapper">
          <textarea id="chatInput" placeholder="Ask about syllabus, or request to be taught a topic... (Press Enter to send)" rows="1"></textarea>
          <button id="sendBtn" class="send-btn" onclick="sendMessage()">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
              <line x1="22" y1="2" x2="11" y2="13"></line>
              <polygon points="22 2 15 22 11 13 2 9 22 2"></polygon>
            </svg>
          </button>
        </div>
      </div>
    </div>

    <!-- Sidebar Controls -->
    <div class="sidebar">
      <div class="sidebar-section">
        <h3>Curriculum Filters</h3>
        <div class="filter-group">
          <label class="filter-label" for="schoolSelect">Target School</label>
          <select id="schoolSelect">
            <option value="">All Schools</option>
          </select>
        </div>
      </div>

      <div class="sidebar-section">
        <h3>Engine Specs</h3>
        <div class="stats-card">
          <div class="stats-item"><span>Architecture:</span> <strong>Hybrid RAG + RRF</strong></div>
          <div class="stats-item"><span>LLM Model:</span> <strong id="modelName">llama3.2</strong></div>
          <div class="stats-item"><span>Dense Model:</span> <strong>MiniLM-L6-v2</strong></div>
          <div class="stats-item"><span>Re-Ranker:</span> <strong>Cross-Encoder</strong></div>
          <div class="stats-item"><span>Knowledge Chunks:</span> <strong id="chunkCount">Loading...</strong></div>
        </div>
      </div>

      <div class="sidebar-section" style="margin-top: auto;">
        <button class="suggest-btn" style="width: 100%; text-align: center;" onclick="clearHistory()">🧹 Clear Conversation</button>
      </div>
    </div>
  </div>

  <script>
    let chatHistory = [];
    const messagesContainer = document.getElementById('messagesContainer');
    const chatInput = document.getElementById('chatInput');
    const sendBtn = document.getElementById('sendBtn');
    const schoolSelect = document.getElementById('schoolSelect');

    // Auto-resize input
    chatInput.addEventListener('input', () => {
      chatInput.style.height = 'auto';
      chatInput.style.height = Math.min(chatInput.scrollHeight, 120) + 'px';
    });

    chatInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });

    // Check system status
    async function checkStatus() {
      try {
        const res = await fetch('/health');
        const data = await res.json();
        document.getElementById('chunkCount').innerText = data.knowledge_chunks || 0;
        document.getElementById('modelName').innerText = data.ollama_model || 'llama3.2';
        if (data.status !== 'healthy') {
          document.getElementById('statusPill').style.borderColor = 'rgba(239, 68, 68, 0.3)';
          document.getElementById('statusPill').style.color = '#ef4444';
          document.getElementById('statusText').innerText = 'Model Degraded';
        }
      } catch (err) {
        console.error("Health check error:", err);
      }
    }

    // Populate programs and schools
    async function loadMetadata() {
      try {
        const res = await fetch('/api/meta/programs');
        const data = await res.json();
        if (data.schools) {
          data.schools.forEach(sch => {
            const opt = document.createElement('option');
            opt.value = sch;
            opt.innerText = sch;
            schoolSelect.appendChild(opt);
          });
        }
      } catch (err) {}
    }

    checkStatus();
    loadMetadata();

    function sendSuggestion(text) {
      chatInput.value = text;
      sendMessage();
    }

    function clearHistory() {
      chatHistory = [];
      messagesContainer.innerHTML = `
        <div class="message-row assistant">
          <div class="avatar bot-avatar">🤖</div>
          <div class="bubble">
            <p><strong>Chat history cleared.</strong> What topic would you like to explore next?</p>
          </div>
        </div>
      `;
    }

    async function sendMessage() {
      const query = chatInput.value.trim();
      if (!query) return;

      // Append user bubble
      appendMessage('user', query);
      chatInput.value = '';
      chatInput.style.height = '24px';
      sendBtn.disabled = true;

      // Placeholder assistant bubble for streaming
      const assistantRow = document.createElement('div');
      assistantRow.className = 'message-row assistant';
      assistantRow.innerHTML = `
        <div class="avatar bot-avatar">🤖</div>
        <div class="bubble">
          <div class="content-text"><span style="color: var(--text-muted); font-style: italic;">Consulting syllabus & preparing lecture...</span></div>
          <div class="source-chips" style="display: none;"></div>
        </div>
      `;
      messagesContainer.appendChild(assistantRow);
      messagesContainer.scrollTop = messagesContainer.scrollHeight;

      const contentDiv = assistantRow.querySelector('.content-text');
      const sourcesDiv = assistantRow.querySelector('.source-chips');

      let accumulatedText = '';
      let receivedSources = [];

      try {
        const payload = {
          query: query,
          stream: true,
          history: chatHistory.slice(-6),
          filter_school: schoolSelect.value || null
        };

        const response = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });

        if (!response.ok) {
          throw new Error('API server returned error: ' + response.statusText);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split('\\n');
          buffer = lines.pop(); // Keep trailing incomplete line

          let currentEvent = null;

          for (const line of lines) {
            if (line.startsWith('event: ')) {
              currentEvent = line.replace('event: ', '').trim();
            } else if (line.startsWith('data: ')) {
              const rawData = line.replace('data: ', '').trim();
              if (!rawData) continue;
              
              try {
                const parsed = JSON.parse(rawData);

                if (currentEvent === 'sources') {
                  receivedSources = parsed;
                  if (receivedSources.length > 0) {
                    sourcesDiv.style.display = 'flex';
                    sourcesDiv.innerHTML = receivedSources.map(s => 
                      `<span class="source-chip">📖 ${s.program} (${s.year})</span>`
                    ).join('');
                  }
                } else if (currentEvent === 'token') {
                  if (accumulatedText === '') {
                    contentDiv.innerHTML = '';
                  }
                  accumulatedText += parsed.token;
                  contentDiv.innerHTML = marked.parse(accumulatedText);
                  messagesContainer.scrollTop = messagesContainer.scrollHeight;
                }
              } catch (e) {
                console.error("Parse error:", e);
              }
            }
          }
        }

        // Save to in-memory history
        chatHistory.push({ role: 'user', content: query });
        chatHistory.push({ role: 'assistant', content: accumulatedText });

      } catch (err) {
        contentDiv.innerHTML = `<span style="color: var(--danger)">⚠ Error: ${err.message}</span>`;
      } finally {
        sendBtn.disabled = false;
        messagesContainer.scrollTop = messagesContainer.scrollHeight;
      }
    }

    function appendMessage(role, text) {
      const row = document.createElement('div');
      row.className = `message-row ${role}`;
      const avatarHtml = role === 'user' 
        ? '<div class="avatar user-avatar">👤</div>' 
        : '<div class="avatar bot-avatar">🤖</div>';
      
      row.innerHTML = `
        ${avatarHtml}
        <div class="bubble">
          ${marked.parse(text)}
        </div>
      `;
      messagesContainer.appendChild(row);
      messagesContainer.scrollTop = messagesContainer.scrollHeight;
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse, summary="Serve Web UI")
def serve_web_ui():
    """Serves the built-in modern interactive chat tutor interface."""
    return HTMLResponse(content=WEB_UI_HTML)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
