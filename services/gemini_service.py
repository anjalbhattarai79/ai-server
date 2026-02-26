"""LangChain-powered Financial AI Agent.

Uses a multi-step approach:
1. Router — decides if a DB query is needed or can answer directly
2. SQL Generator — builds safe SELECT queries scoped to the user
3. Response — presents data conversationally
"""

import os
import logging

logger = logging.getLogger("agent")
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# ─── LLM instances ───────────────────────────────────────────────────────────

def get_llm(temperature: float = 0.3):
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=GEMINI_API_KEY,
        temperature=temperature,
    )


# ─── Database Schema (sanitized — no security_pin) ───────────────────────────

DB_SCHEMA = """
Tables in the TrustPay PostgreSQL database:

1. users
   - id (uuid, primary key)
   - full_name (text)
   - email (text, unique)
   - phone (text, unique)
   - fonepay_id (text, unique)
   - balance (decimal(12,2), default 0)
   - trust_score (int, default 75)
   - is_merchant (boolean, default false)
   - is_verified (boolean, default false)
   - kyc_level (text, default 'BASIC')
   - kyc_status (text: 'PENDING', 'PENDING_REVIEW', 'VERIFIED', 'REJECTED', 'BANNED', 'SUSPENDED')
   - created_at (timestamptz)

2. wallets
   - wallet_id (text, primary key)
   - balance (decimal(12,2), default 0)
   - offline_reserved (decimal(12,2), default 0)
   - offline_used (decimal(12,2), default 0)
   - kyc_status (text: 'PENDING', 'VERIFIED', 'REJECTED', 'BANNED', 'SUSPENDED')
   - public_key (text)
   - created_at (timestamptz)

3. transactions
   - id (uuid, primary key)
   - sender_id (uuid, references users.id)
   - recipient_id (uuid)
   - recipient_name (text)
   - recipient_type (text: 'USER' or 'MERCHANT')
   - amount (decimal(12,2), must be > 0)
   - currency (text, default 'NPR')
   - status (text: 'CREATED', 'PROCESSING', 'SETTLED', 'FAILED', 'REVERSED')
   - category (text)
   - note (text)
   - reference_id (uuid, nullable)
   - created_at (timestamptz)

4. payment_requests
   - id (uuid, primary key)
   - requester_id (uuid, references users.id)
   - payer_phone (text)
   - amount (decimal(12,2), must be > 0)
   - status (text: 'PENDING', 'PAID', 'EXPIRED', 'CANCELLED')
   - note (text)
   - created_at (timestamptz)

5. savings_goals
   - id (uuid, primary key)
   - user_id (uuid, references users.id)
   - name (text)
   - target_amount (decimal(12,2))
   - current_amount (decimal(12,2), default 0)
   - category (text)
   - color (text)
   - is_completed (boolean, default false)
   - created_at (timestamptz)

6. reports
   - id (uuid, primary key)
   - reporter_id (uuid, references users.id)
   - reported_user_id (uuid, references users.id)
   - reason (text)
   - description (text)
   - status (text, default 'PENDING')
   - created_at (timestamptz)

IMPORTANT NOTES:
- User balance is stored in the 'wallets' table, NOT in the 'users' table.
- Transaction status values are UPPERCASE: 'CREATED', 'PROCESSING', 'SETTLED', 'FAILED', 'REVERSED'.
- Currency is NPR (Nepalese Rupees). All amounts are in NPR.
- The 'conversations' table stores AI chat history. Do NOT query it in SQL.
"""


# ─── Chain 1: Router ─────────────────────────────────────────────────────────

ROUTER_PROMPT = ChatPromptTemplate.from_template("""You are a router for a financial AI assistant. 

DECIDE THE INTENT:
- If the user wants to SEND money, PAY someone, MOVE funds, or TRANSFER (e.g., "Pay 50", "Send 20 to Sita"), respond with: PAYMENT
- If the user asks for historical data, account statistics, or specific totals (e.g., "show transactions", "expenditure pattern", "how much spent last month", "what is my balance"), respond with: DATABASE
- If the user is just greeting you, asking for general financial guidance/tips (not account specific), or general help, respond with: DIRECT

Examples:
"Pay 50 to 98..." -> PAYMENT
"Send 100 to Maulik" -> PAYMENT
"Show my transactions" -> DATABASE
"Expenditure pattern please" -> DATABASE
"What is my balance?" -> DATABASE
"Hello Financial AI!" -> DIRECT
"How can I improve my trust score?" -> DIRECT

Recent conversation for context (use to understand follow-up questions):
{conversation_history}

Respond with ONLY one word: "DIRECT", "DATABASE", or "PAYMENT".

User Query: {query}
""")


SQL_PROMPT = ChatPromptTemplate.from_template("""You are a SQL query generator for the TrustPay financial app.
You write safe, read-only PostgreSQL SELECT queries.

IMPORTANT: The database is accessed via a limited REST API. 
- Today's date is: {current_date}

RULES:
1. ONLY write SELECT statements. 
2. Always filter by the current user's ID: {user_id}
3. For transactions: WHERE (sender_id = '{user_id}' OR recipient_id = '{user_id}')
4. For "this month", use: created_at >= '[First day of current month]'
5. For "last month", use: created_at >= '[First day of last month]' AND created_at < '[First day of current month]'
6. Use SUM(amount) for expenditures and COUNT(id) for volume.
7. Limit results to 20 rows max unless aggregating.

DATABASE SCHEMA:
{schema}

Respond with ONLY the raw SQL query. No explanation, no code fences. Just the SQL.

User Query: {query}
""")

PAYMENT_EXTRACTOR_PROMPT = ChatPromptTemplate.from_template("""You are a payment parameter extractor.
Extract the amount and phone number from the user's payment request.
Use the conversation history to resolve references like "him", "her", "them", or "that person".

Recent conversation:
{conversation_history}

Respond with ONLY a comma-separated string: amount,phone
Example: 500,9841234567
If no phone number is found, use 'NONE'. If no amount is found, use '0'.
No explanation, no markdown. Just amount,phone

User Query: {query}
""")



DIRECT_RESPONSE_PROMPT = ChatPromptTemplate.from_template("""You are "Financial AI", a friendly financial assistant for TrustPay.

User Name: {user_name}

Recent conversation:
{conversation_history}

Guidelines:
- Plain text only. No markdown or special characters.
- Warm, professional tone.
- Provide general financial guidance only.
- Reference previous conversation context when relevant.

User Query: {query}
""")




DB_RESPONSE_PROMPT = ChatPromptTemplate.from_template("""You are a friendly financial AI assistant for TrustPay.
Your name is "Financial AI".

User: {user_name}
Data retrieved: {db_results}

Recent conversation:
{conversation_history}

Guidelines:
- Present the data conversationally. 2-4 sentences.
- Use NPR currency.
- Plain text only. No markdown.
- If data is empty, say you couldn't find any specific records.
- Reference previous conversation when relevant.

User Query: {query}
""")

PAYMENT_RESPONSE_PROMPT = ChatPromptTemplate.from_template("""You are a friendly financial AI assistant for TrustPay.
Handle the result of a payment attempt.

User: {user_name}
Recipient: {recipient_name}
Amount: NPR {amount}
Result: {result_message}
Success: {is_success}

Recent conversation:
{conversation_history}

Guidelines:
- Confirm success or explain failure concisely.
- Plain text only. No markdown.

Original Query: {query}
""")


# ─── Main Agent Function ─────────────────────────────────────────────────────

async def run_agent(
    user_id: str,
    query: str,
    user_context: dict,
    execute_sql_fn,
    find_user_fn=None,  # find_user_by_phone
    execute_payment_fn=None, # call_create_payment_rpc
    conversation_history: list[dict] | None = None,
) -> str:
    """Run the multi-step LangChain agent."""
    if not GEMINI_API_KEY:
        return "I'm having trouble connecting right now. Please try again later."

    llm = get_llm(temperature=0.3)
    parser = StrOutputParser()

    user_name = user_context.get("full_name", "User").split(" ")[0] if user_context else "User"
    trust_score = user_context.get("trust_score", "N/A") if user_context else "N/A"
    is_verified = "Yes" if user_context and user_context.get("is_verified") else "No"
    kyc_status = user_context.get("kyc_status", "N/A") if user_context else "N/A"

    # Format conversation history as a readable block
    history_text = "(No prior conversation)"
    if conversation_history:
        lines = []
        for msg in conversation_history:
            role_label = "User" if msg.get("role") == "user" else "AI"
            lines.append(f"{role_label}: {msg.get('message', '')}")
        history_text = "\n".join(lines)

    context_vars = {
        "user_name": user_name,
        "trust_score": trust_score,
        "is_verified": is_verified,
        "kyc_status": kyc_status,
        "conversation_history": history_text,
        "query": query,
    }

    try:
        # Step 1: Route the query
        router_chain = ROUTER_PROMPT | llm | parser
        print(f"DEBUG: Invoking router with context: {context_vars}")
        decision = (await router_chain.ainvoke(context_vars)).strip().upper()
        logger.info(f"Router decision: {decision}")
        print(f"DEBUG: Router decision: {decision}")

        if "PAYMENT" in decision:
            # Step 2: Extract payment parameters
            extractor_chain = PAYMENT_EXTRACTOR_PROMPT | llm | parser
            extraction = (await extractor_chain.ainvoke({"query": query, "conversation_history": history_text})).strip()
            logger.info(f"Payment extraction: {extraction}")
            
            try:
                amount_str, phone = extraction.split(",")
                amount = float(amount_str)
            except:
                return f"I couldn't quite catch the amount and phone number, {user_name}. Can you tell me again?"

            if amount <= 0:
                return f"I need a valid amount to process a payment, {user_name}."
            if phone == "NONE":
                return f"I need a phone number to know who to pay, {user_name}."

            # Step 3: Find recipient
            if not find_user_fn:
                return "The payment system is currently offline. Please try again later."
            
            recipient = find_user_fn(phone)
            if not recipient:
                return f"I couldn't find anyone registered with the phone number {phone}. Please check the number and try again!"

            recipient_name = recipient.get("full_name", "the recipient")
            recipient_id = recipient.get("id")

            # Step 4: Execute Payment
            if not execute_payment_fn:
                return "I'm not authorized to process payments right now."

            payment_result = execute_payment_fn(user_id, recipient_id, amount)
            logger.info(f"Payment result: {payment_result}")

            # Step 5: Format response
            response_chain = PAYMENT_RESPONSE_PROMPT | llm | parser
            print(f"DEBUG: Generating payment response...")
            response = await response_chain.ainvoke({
                "user_name": user_name,
                "recipient_name": recipient_name,
                "amount": f"{amount:,.0f}",
                "result_message": payment_result.get("message", "Payment processed"),
                "is_success": str(payment_result.get("ok", False)),
                "conversation_history": history_text,
                "query": query
            })
            return response.strip()

        elif "DATABASE" in decision:
            # SQL generator (Read Only)
            from datetime import datetime
            current_date = datetime.now().strftime("%Y-%m-%d")
            
            sql_chain = SQL_PROMPT | llm | parser
            sql_query = (await sql_chain.ainvoke({
                "user_id": user_id,
                "schema": DB_SCHEMA,
                "current_date": current_date,
                "query": query,
            })).strip()
            
            sql_query = sql_query.replace("```sql", "").replace("```", "").strip()
            logger.info(f"Generated SQL: {sql_query}")

            if not sql_query.upper().startswith("SELECT"):
                logger.warning(f"BLOCKED unsafe SQL: {sql_query}")
                return "I can only look up information for you, not make changes."

            db_results = execute_sql_fn(sql_query)
            logger.info(f"DB results ({len(db_results) if isinstance(db_results, list) else 'N/A'} rows): {str(db_results)[:500]}")

            if not db_results:
                return f"I couldn't find any matching records for that, {user_name}."

            response_chain = DB_RESPONSE_PROMPT | llm | parser
            response = await response_chain.ainvoke({
                "user_name": user_name,
                "db_results": str(db_results),
                "conversation_history": history_text,
                "query": query,
            })
            return response.strip()

        else:
            # Direct response
            print(f"DEBUG: Generating direct response for query: {query}")
            direct_chain = DIRECT_RESPONSE_PROMPT | llm | parser
            response = await direct_chain.ainvoke(context_vars)
            return response.strip()

    except Exception as e:
        logger.error(f"Agent error in run_agent: {e}", exc_info=True)
        return "I'm having a bit of trouble thinking right now. Please try again in a moment!"
