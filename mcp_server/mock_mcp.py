"""
Mock MCP Server
Simulates a file system and database with intentional failure scenarios
to test agent resilience and retry logic.
"""

import random
from typing import Any
from pydantic import BaseModel


# ─────────────────────────────────────────────
# Mock state (in-memory "file system" + "DB")
# ─────────────────────────────────────────────

MOCK_FILESYSTEM = {
    "/data/reports/q1_sales.csv": "date,revenue\n2024-01-01,5000\n2024-01-02,6200",
    "/data/reports/q2_sales.csv": "date,revenue\n2024-04-01,7100\n2024-04-02,8300",
    "/data/config/settings.json": '{"theme": "dark", "notifications": true}',
    "/home/user/notes.txt": "Meeting at 3pm. Buy milk.",
}

MOCK_DATABASE = {
    "users": {
        "u001": {"name": "Alice", "email": "alice@example.com", "plan": "pro"},
        "u002": {"name": "Bob",   "email": "bob@example.com",   "plan": "free"},
    },
    "orders": {
        "o101": {"user_id": "u001", "product": "Widget A", "status": "shipped"},
        "o102": {"user_id": "u002", "product": "Widget B", "status": "pending"},
    },
}


# ─────────────────────────────────────────────
# Tool result model
# ─────────────────────────────────────────────

class ToolResult(BaseModel):
    success: bool
    data: Any = None
    error: str = ""


# ─────────────────────────────────────────────
# File system tools
# ─────────────────────────────────────────────

def read_file(path: str) -> ToolResult:
    """Read a file by exact path."""
    if path not in MOCK_FILESYSTEM:
        return ToolResult(success=False, error=f"FileNotFoundError: '{path}' does not exist.")
    return ToolResult(success=True, data=MOCK_FILESYSTEM[path])


def search_files(keyword: str) -> ToolResult:
    """Search for files whose path contains the keyword."""
    matches = [p for p in MOCK_FILESYSTEM if keyword.lower() in p.lower()]
    if not matches:
        return ToolResult(success=False, error=f"No files found matching '{keyword}'.")
    return ToolResult(success=True, data=matches)


def delete_file(path: str) -> ToolResult:
    """Delete a file — DESTRUCTIVE ACTION, requires HITL approval."""
    if path not in MOCK_FILESYSTEM:
        return ToolResult(success=False, error=f"FileNotFoundError: '{path}' does not exist.")
    del MOCK_FILESYSTEM[path]
    return ToolResult(success=True, data=f"File '{path}' deleted successfully.")


def write_file(path: str, content: str) -> ToolResult:
    """Write/overwrite a file."""
    MOCK_FILESYSTEM[path] = content
    return ToolResult(success=True, data=f"File '{path}' written successfully.")


# ─────────────────────────────────────────────
# Database tools
# ─────────────────────────────────────────────

def query_db(table: str, record_id: str) -> ToolResult:
    """Query a single record from the database."""
    if table not in MOCK_DATABASE:
        return ToolResult(success=False, error=f"TableNotFoundError: table '{table}' does not exist.")
    record = MOCK_DATABASE[table].get(record_id)
    if record is None:
        return ToolResult(success=False, error=f"RecordNotFoundError: no record '{record_id}' in '{table}'.")
    return ToolResult(success=True, data={record_id: record})


def list_table(table: str) -> ToolResult:
    """List all records in a table."""
    if table not in MOCK_DATABASE:
        return ToolResult(success=False, error=f"TableNotFoundError: table '{table}' does not exist.")
    return ToolResult(success=True, data=MOCK_DATABASE[table])


def update_db(table: str, record_id: str, updates: dict) -> ToolResult:
    """Update a database record — DESTRUCTIVE ACTION, requires HITL approval."""
    if table not in MOCK_DATABASE:
        return ToolResult(success=False, error=f"TableNotFoundError: table '{table}' does not exist.")
    if record_id not in MOCK_DATABASE[table]:
        return ToolResult(success=False, error=f"RecordNotFoundError: no record '{record_id}' in '{table}'.")
    MOCK_DATABASE[table][record_id].update(updates)
    return ToolResult(success=True, data=f"Record '{record_id}' updated: {updates}")


def delete_db_record(table: str, record_id: str) -> ToolResult:
    """Delete a database record — DESTRUCTIVE ACTION, requires HITL approval."""
    if table not in MOCK_DATABASE:
        return ToolResult(success=False, error=f"TableNotFoundError: table '{table}' does not exist.")
    if record_id not in MOCK_DATABASE[table]:
        return ToolResult(success=False, error=f"RecordNotFoundError: no record '{record_id}' in '{table}'.")
    del MOCK_DATABASE[table][record_id]
    return ToolResult(success=True, data=f"Record '{record_id}' deleted from '{table}'.")


# ─────────────────────────────────────────────
# Tool registry (maps name → callable)
# ─────────────────────────────────────────────

TOOL_REGISTRY = {
    "read_file":        read_file,
    "search_files":     search_files,
    "delete_file":      delete_file,
    "write_file":       write_file,
    "query_db":         query_db,
    "list_table":       list_table,
    "update_db":        update_db,
    "delete_db_record": delete_db_record,
}

# Actions that require human approval before execution
DESTRUCTIVE_TOOLS = {"delete_file", "update_db", "delete_db_record"}
