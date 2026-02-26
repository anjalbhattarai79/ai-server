"""TrustPay Financial AI — FastAPI Server.

Handles AI chat requests using a LangChain agent that:
1. Routes queries (direct answer vs. database lookup)
2. Generates safe SQL when needed
3. Returns conversational responses with real data
"""

import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from models import ChatRequest, ChatResponse
from services.supabase_service import (
    fetch_user_profile, 
    execute_sql, 
    find_user_by_phone, 
    call_create_payment_rpc,
    save_message,
    fetch_recent_conversations,
)
from services.gemini_service import run_agent

# Configure logging so agent decisions show in the terminal
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-8s | %(levelname)-5s | %(message)s",
    datefmt="%H:%M:%S",
)
# Reduce noise from httpx/httpcore
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

app = FastAPI(
    title="TrustPay Financial AI",
    description="LangChain-powered Financial AI chatbot backend",
    version="2.0.0",
)

# Allow requests from React Native (Expo) on any origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    """Simple health-check endpoint."""
    return {"status": "ok", "version": "2.0.0", "engine": "langchain"}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Process a Financial AI chat message using the LangChain agent.

    Flow:
    1. Fetch basic user profile from Supabase
    2. Pass to LangChain agent which decides if DB query is needed
    3. If needed: generate SQL → execute → present results
    4. If not: answer directly from context
    """
    try:
        # 1. Fetch basic user context
        profile = fetch_user_profile(request.user_id)

        # 2. Fetch recent conversation history from DB (last 10 messages)
        db_history = fetch_recent_conversations(request.user_id, limit=10)

        # 3. Save the user's incoming message
        save_message(request.user_id, "user", request.query)

        # 4. Run the LangChain agent with DB-sourced history
        response_text = await run_agent(
            user_id=request.user_id,
            query=request.query,
            user_context=profile or {},
            execute_sql_fn=execute_sql,
            find_user_fn=find_user_by_phone,
            execute_payment_fn=call_create_payment_rpc,
            conversation_history=db_history,
        )

        # 5. Save the AI's response
        save_message(request.user_id, "model", response_text)

        return ChatResponse(response=response_text)

    except Exception as e:
        print(f"Chat endpoint error: {e}")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your request.",
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
