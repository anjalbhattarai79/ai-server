"""Supabase data service — fetches user profile and transactions via REST API.

Uses `requests` instead of the supabase SDK to avoid httpx DNS issues on Windows.
"""

import os
import logging
import requests
from dotenv import load_dotenv

logger = logging.getLogger("sql")

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")

HEADERS = {
    "apikey": SUPABASE_KEY,
    "Authorization": f"Bearer {SUPABASE_KEY}",
    "Content-Type": "application/json",
}

REST_URL = f"{SUPABASE_URL}/rest/v1"


def fetch_user_profile(user_id: str) -> dict | None:
    """Fetch user profile data from Supabase REST API."""
    try:
        url = (
            f"{REST_URL}/users"
            f"?id=eq.{user_id}"
            f"&select=id,full_name,phone,balance,trust_score,is_merchant,is_verified,kyc_level,kyc_status,created_at"
        )
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if not data:
            return None
        return data[0]
    except Exception as e:
        logger.error(f"Error fetching user profile: {e}")
        return None


def find_user_by_phone(phone: str) -> dict | None:
    """Find a user by their phone number using fuzzy matching."""
    try:
        # Standardize phone: remove spaces and dashes
        clean_phone = phone.replace(" ", "").replace("-", "").replace("+", "")
        # Remove country code if it's there (assuming 977 for now)
        if clean_phone.startswith("977"):
            clean_phone = clean_phone[3:]
        
        # Use LIKE matching to find the number anywhere in the string
        # This handles cases like 977-98..., +97798..., 98...
        url = f"{REST_URL}/users?phone=ilike.*{clean_phone}&select=id,full_name"
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        
        if not data:
            return None
        return data[0]
    except Exception as e:
        logger.error(f"Error finding user by phone: {e}")
        return None


def save_message(user_id: str, role: str, message: str) -> bool:
    """Save a chat message to the conversations table."""
    try:
        url = f"{REST_URL}/conversations"
        payload = {
            "user_id": user_id,
            "role": role,
            "message": message,
        }
        resp = requests.post(url, headers=HEADERS, json=payload, timeout=10)
        resp.raise_for_status()
        return True
    except Exception as e:
        logger.error(f"Error saving message: {e}")
        return False


def fetch_recent_conversations(user_id: str, limit: int = 10) -> list[dict]:
    """Fetch the last N messages for a user, returned in chronological order."""
    try:
        url = (
            f"{REST_URL}/conversations"
            f"?user_id=eq.{user_id}"
            f"&select=role,message,created_at"
            f"&order=created_at.desc"
            f"&limit={limit}"
        )
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        # Reverse so oldest first (chronological order)
        data.reverse()
        return data
    except Exception as e:
        logger.error(f"Error fetching conversations: {e}")
        return []


def call_create_payment_rpc(sender_id: str, recipient_id: str, amount: float) -> dict:
    """Call the Supabase RPC function 'create_payment'."""
    try:
        url = f"{SUPABASE_URL}/rest/v1/rpc/create_payment"
        payload = {
            "p_sender_id": sender_id,
            "p_recipient_id": recipient_id,
            "p_recipient_type": "USER",
            "p_amount": amount,
            "p_currency": "NPR",
            "p_force": False
        }
        resp = requests.post(url, headers=HEADERS, json=payload, timeout=15)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.error(f"Error calling payment RPC: {e}")
        return {"ok": False, "message": str(e)}


def fetch_recent_transactions(user_id: str, limit: int = 20) -> list[dict]:
    """Fetch the user's recent transactions from Supabase REST API."""
    try:
        url = (
            f"{REST_URL}/transactions"
            f"?or=(sender_id.eq.{user_id},recipient_id.eq.{user_id})"
            f"&order=created_at.desc"
            f"&limit={limit}"
            f"&select=*"
        )
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if not data:
            return []

        transactions = []
        for tx in data:
            direction = "SENT" if tx.get("sender_id") == user_id else "RECEIVED"
            transactions.append(
                {
                    "id": tx["id"],
                    "direction": direction,
                    "amount": float(tx["amount"]),
                    "currency": tx.get("currency", "NPR"),
                    "recipient_name": tx.get("recipient_name", "Unknown"),
                    "recipient_type": tx.get("recipient_type", "USER"),
                    "category": tx.get("category", "UNCATEGORIZED"),
                    "status": tx["status"],
                    "note": tx.get("note"),
                    "created_at": tx["created_at"],
                }
            )
        return transactions
    except Exception as e:
        print(f"Error fetching transactions: {e}")
        return []


def compute_transaction_stats(transactions: list[dict]) -> dict:
    """Compute aggregate statistics from a list of transactions."""
    total_sent = 0.0
    total_received = 0.0
    sent_count = 0
    received_count = 0
    recipient_map: dict[str, dict] = {}
    category_map: dict[str, dict] = {}

    for tx in transactions:
        amount = tx["amount"]
        if tx["direction"] == "SENT":
            total_sent += amount
            sent_count += 1
            name = tx["recipient_name"]
            if name not in recipient_map:
                recipient_map[name] = {"total_amount": 0, "count": 0}
            recipient_map[name]["total_amount"] += amount
            recipient_map[name]["count"] += 1
        else:
            total_received += amount
            received_count += 1

        cat = tx["category"]
        if cat not in category_map:
            category_map[cat] = {"total_amount": 0, "count": 0}
        category_map[cat]["total_amount"] += amount
        category_map[cat]["count"] += 1

    top_recipients = sorted(
        [{"name": k, **v} for k, v in recipient_map.items()],
        key=lambda x: x["total_amount"],
        reverse=True,
    )[:5]

    top_categories = sorted(
        [{"category": k, **v} for k, v in category_map.items()],
        key=lambda x: x["total_amount"],
        reverse=True,
    )[:5]

    total = len(transactions)
    return {
        "total_sent": total_sent,
        "total_received": total_received,
        "net_flow": total_received - total_sent,
        "transaction_count": total,
        "sent_count": sent_count,
        "received_count": received_count,
        "top_recipients": top_recipients,
        "top_categories": top_categories,
        "average_transaction_amount": (total_sent + total_received) / total
        if total > 0
        else 0,
    }


def fetch_all_ai_context(user_id: str) -> dict:
    """Fetch everything the AI needs in one call."""
    profile = fetch_user_profile(user_id)
    transactions = fetch_recent_transactions(user_id, 20)
    stats = compute_transaction_stats(transactions)
    return {
        "profile": profile,
        "recent_transactions": transactions,
        "stats": stats,
    }


def execute_sql(sql_query: str) -> list[dict] | None:
    """Execute a raw SQL SELECT query via Supabase's REST RPC.
    
    Uses the PostgREST /rpc endpoint to run raw SQL.
    Only SELECT statements should be passed here.
    """
    try:
        # Use Supabase's RPC to execute raw SQL via a postgres function
        # We'll use the PostgREST approach: query the table directly
        # For complex SQL, we call the /rest/v1/rpc endpoint
        
        # Safety: strip and verify it's a SELECT
        clean = sql_query.strip().rstrip(";")
        if not clean.upper().startswith("SELECT"):
            print(f"[SQL] BLOCKED non-SELECT query: {clean}")
            return None

        # Execute via Supabase's pg_net or direct REST
        # PostgREST doesn't support raw SQL natively, so we use a workaround:
        # Call a Supabase Edge Function or use the SQL endpoint
        url = f"{SUPABASE_URL}/rest/v1/rpc/execute_readonly_query"
        resp = requests.post(
            url,
            headers=HEADERS,
            json={"query_text": clean},
            timeout=15,
        )
        
        if resp.status_code == 404:
            # RPC function doesn't exist — fall back to parsing SQL and using REST
            print("[SQL] RPC not available, falling back to REST query parsing")
            return _execute_via_rest(clean)
        
        resp.raise_for_status()
        return resp.json()

    except Exception as e:
        print(f"[SQL] Execute error: {e}")
        return None


def _execute_via_rest(sql: str) -> list[dict] | None:
    """Fallback: parse simple SQL and execute via PostgREST endpoints.
    
    Handles common patterns like:
    - SELECT ... FROM users WHERE id = '...'
    - SELECT ... FROM transactions WHERE sender_id = '...'
    - SELECT SUM(...), COUNT(...) FROM transactions WHERE ...
    """
    import re
    
    sql_upper = sql.upper()
    
    try:
        # Detect the table being queried
        table_match = re.search(r'FROM\s+(?:public\.)?(\w+)', sql, re.IGNORECASE)
        if not table_match:
            print(f"[SQL] Could not parse table from: {sql}")
            return None
        
        table = table_match.group(1)
        
        # For aggregate queries (SUM, COUNT, AVG), we need a different approach
        has_aggregate = any(agg in sql_upper for agg in ['SUM(', 'COUNT(', 'AVG(', 'MAX(', 'MIN('])
        
        if has_aggregate:
            # For aggregates, fetch raw data and compute in Python
            return _execute_aggregate_query(sql, table)
        
        # Build PostgREST URL for simple SELECT
        select_match = re.search(r'SELECT\s+(.+?)\s+FROM', sql, re.IGNORECASE)
        columns = select_match.group(1).strip() if select_match else "*"
        # Remove spaces around commas for PostgREST compatibility
        columns = re.sub(r'\s*,\s*', ',', columns)
        
        # Parse WHERE clause
        where_match = re.search(r'WHERE\s+(.+?)(?:\s+ORDER|\s+LIMIT|\s+GROUP|\s*$)', sql, re.IGNORECASE)
        
        params = f"?select={columns}" if columns != "*" else "?select=*"
        
        if where_match:
            where_clause = where_match.group(1).strip()
            params += "&" + _where_to_postgrest(where_clause)
        
        # Parse ORDER BY
        order_match = re.search(r'ORDER\s+BY\s+(\w+)(?:\s+(ASC|DESC))?', sql, re.IGNORECASE)
        if order_match:
            col = order_match.group(1)
            direction = order_match.group(2) or "ASC"
            params += f"&order={col}.{'desc' if direction.upper() == 'DESC' else 'asc'}"
        
        # Parse LIMIT
        limit_match = re.search(r'LIMIT\s+(\d+)', sql, re.IGNORECASE)
        if limit_match:
            params += f"&limit={limit_match.group(1)}"
        else:
            params += "&limit=20"
        
        url = f"{REST_URL}/{table}{params}"
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        return resp.json()
        
    except Exception as e:
        print(f"[SQL] REST fallback error: {e}")
        return None


def _where_to_postgrest(where: str) -> str:
    """Convert a simple SQL WHERE clause to PostgREST query params."""
    import re
    
    # Handle OR conditions — PostgREST requires dot notation inside or=()
    if ' OR ' in where.upper():
        parts = re.split(r'\s+OR\s+', where, flags=re.IGNORECASE)
        conditions = []
        for part in parts:
            part = part.strip().strip("()")
            cond = _single_condition_to_postgrest(part, use_dot=True)
            if cond:
                conditions.append(cond)
        if conditions:
            return "or=(" + ",".join(conditions) + ")"
        return ""
    
    # Handle AND conditions
    parts = re.split(r'\s+AND\s+', where, flags=re.IGNORECASE)
    params = []
    for part in parts:
        part = part.strip().strip("()")
        cond = _single_condition_to_postgrest(part)
        if cond:
            params.append(cond)
    return "&".join(params)


def _single_condition_to_postgrest(condition: str, use_dot: bool = False) -> str:
    """Convert a single SQL condition to PostgREST format.
    
    Args:
        condition: SQL condition like "col = 'val'"
        use_dot: If True, use dot notation (col.eq.val) for inside or=().
                 If False, use equals notation (col=eq.val) for top-level params.
    """
    import re
    
    condition = condition.strip()
    sep = "." if use_dot else "="
    
    # Handle: column >= value
    m = re.match(r"(\w+)\s*>=\s*'?([^']+)'?", condition)
    if m:
        return f"{m.group(1)}{sep}gte.{m.group(2).strip()}"
    
    # Handle: column <= value
    m = re.match(r"(\w+)\s*<=\s*'?([^']+)'?", condition)
    if m:
        return f"{m.group(1)}{sep}lte.{m.group(2).strip()}"
    
    # Handle: column = value
    m = re.match(r"(\w+)\s*=\s*'?([^']+)'?", condition)
    if m:
        return f"{m.group(1)}{sep}eq.{m.group(2).strip()}"
    
    return ""


def _execute_aggregate_query(sql: str, table: str) -> list[dict] | None:
    """Handle aggregate SQL by fetching data and computing in Python."""
    import re
    
    # Extract WHERE clause to filter data
    where_match = re.search(r'WHERE\s+(.+?)(?:\s+GROUP|\s+ORDER|\s+LIMIT|\s*$)', sql, re.IGNORECASE)
    
    params = "?select=*"
    if where_match:
        where_clause = where_match.group(1).strip()
        postgrest_filter = _where_to_postgrest(where_clause)
        if postgrest_filter:
            params += "&" + postgrest_filter
    
    params += "&limit=1000"  # Get enough data for aggregation
    
    url = f"{REST_URL}/{table}{params}"
    resp = requests.get(url, headers=HEADERS, timeout=10)
    resp.raise_for_status()
    rows = resp.json()
    
    if not rows:
        return []
    
    sql_upper = sql.upper()
    result = {}
    
    # Parse aggregate functions
    select_match = re.search(r'SELECT\s+(.+?)\s+FROM', sql, re.IGNORECASE)
    if not select_match:
        return rows
    
    select_clause = select_match.group(1)
    agg_patterns = re.findall(r'(SUM|COUNT|AVG|MAX|MIN)\s*\(\s*(\w+|\*)\s*\)(?:\s+AS\s+(\w+))?', select_clause, re.IGNORECASE)
    
    for func, col, alias in agg_patterns:
        func = func.upper()
        label = alias if alias else f"{func.lower()}_{col}"
        
        if func == "COUNT":
            result[label] = len(rows)
        elif func == "SUM" and col != "*":
            result[label] = sum(float(r.get(col, 0) or 0) for r in rows)
        elif func == "AVG" and col != "*":
            vals = [float(r.get(col, 0) or 0) for r in rows]
            result[label] = sum(vals) / len(vals) if vals else 0
        elif func == "MAX" and col != "*":
            result[label] = max(float(r.get(col, 0) or 0) for r in rows)
        elif func == "MIN" and col != "*":
            result[label] = min(float(r.get(col, 0) or 0) for r in rows)
    
    return [result] if result else rows

