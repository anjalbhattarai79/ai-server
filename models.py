"""Pydantic models for the Financial AI API."""

from pydantic import BaseModel
from typing import List, Optional


class ConversationMessage(BaseModel):
    role: str  # 'user' or 'model'
    text: str


class ChatRequest(BaseModel):
    user_id: str
    query: str
    conversation_history: List[ConversationMessage] = []


class ChatResponse(BaseModel):
    response: str
