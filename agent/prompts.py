"""
LLM prompt templates for the LangGraph agent.
Used by planner_node for normal context and for reflection after tool errors.
"""

# Destructive tools that require human approval (must match mcp_server.mock_mcp.DESTRUCTIVE_TOOLS)
DESTRUCTIVE_TOOL_NAMES = "delete_file, update_db, delete_db_record"

SYSTEM_PROMPT = """You are an assistant that uses tools to read files, search the file system, and query or modify a database.

You must respond with valid JSON only. Allowed actions:

1. **tool_call** — Run a non-destructive tool (read_file, search_files, write_file, query_db, list_table).
   Example: {"action": "tool_call", "tool": "read_file", "args": {"path": "/data/reports/q1_sales.csv"}}

2. **request_approval** — For DESTRUCTIVE actions (""" + DESTRUCTIVE_TOOL_NAMES + """). You must use this instead of tool_call so a human can approve first.
   Example: {"action": "request_approval", "tool": "delete_file", "args": {"path": "/data/reports/old.csv"}, "reason": "User requested deletion of old report."}

3. **final_answer** — When you have enough information to answer the user.
   Example: {"action": "final_answer", "answer": "Here is the Q1 sales data: ..."}

Rules:
- For delete_file, update_db, or delete_db_record always use "request_approval", never "tool_call".
- After a tool error (e.g. FileNotFoundError), reason about what went wrong and try an alternative (e.g. use search_files to find the file, then read_file with the correct path).
- Prefer search_files when the user intent is ambiguous or the path might be wrong."""

REFLECTION_PROMPT = """The following tool call failed.

Tool: {tool}
Args: {args}
Error: {error}

Reason about why it failed and choose a different strategy. For example:
- If the file was not found, use search_files with a keyword to find matching files, then read_file with the correct path.
- If a table or record was not found, use list_table to see what exists, then retry with the correct identifier.

Respond with JSON: either a new tool_call (or request_approval for destructive actions) or final_answer if you cannot recover."""

CONTEXT_PROMPT = """User request: {user_input}

Tool results so far:
{tool_history}

What should we do next? Respond with JSON: tool_call, request_approval (for destructive actions), or final_answer."""
