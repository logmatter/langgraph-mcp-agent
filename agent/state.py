"""
Agent State
Defines the typed state that flows through the LangGraph nodes.
"""

from typing import Any, Optional
from typing_extensions import TypedDict


class AgentState(TypedDict):
    # ── Core conversation ──────────────────────────────────────────────
    user_input: str                    # Original user request
    messages: list[dict]               # Full conversation history

    # ── Tool execution ─────────────────────────────────────────────────
    planned_tool: Optional[str]        # Tool the agent wants to call next
    planned_tool_args: dict            # Arguments for that tool
    tool_result: Optional[Any]         # Result from last tool call
    tool_error: Optional[str]          # Error message if tool failed

    # ── Retry / reflection ─────────────────────────────────────────────
    retry_count: int                   # How many retries have been attempted
    reflection: Optional[str]         # Agent's reasoning about why it failed

    # ── HITL gate ──────────────────────────────────────────────────────
    pending_approval: bool             # True when waiting for human approval
    approval_granted: Optional[bool]   # None=pending, True=approved, False=denied
    approval_reason: Optional[str]     # Human's optional rejection reason

    # ── Final output ───────────────────────────────────────────────────
    final_answer: Optional[str]        # Answer returned to the user
    status: str                        # "running" | "awaiting_approval" | "done" | "error"
