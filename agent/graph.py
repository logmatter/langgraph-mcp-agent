"""
LangGraph Agent
Implements:
  1. Tool Failure Recovery  – Reflection/Retry loop (max 3 retries)
  2. Human-in-the-Loop Gate – Pause + approval before destructive actions
"""

import json
import os
import re
from typing import Literal

from langgraph.graph import StateGraph, END

from agent.state import AgentState
from agent.prompts import SYSTEM_PROMPT, REFLECTION_PROMPT, CONTEXT_PROMPT
from mcp_server.mock_mcp import TOOL_REGISTRY, DESTRUCTIVE_TOOLS

MAX_RETRIES = 3


# ─────────────────────────────────────────────────────────────────────────────
# LLM helper (works with OpenAI OR a simple stub for offline testing)
# ─────────────────────────────────────────────────────────────────────────────

def call_llm(messages: list[dict]) -> str:
    """Call the LLM. Falls back to a deterministic stub if no API key."""
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key or api_key == "sk-fake":
        return _stub_llm(messages)

    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0,
    )
    return response.choices[0].message.content


def _stub_llm(messages: list[dict]) -> str:
    """
    Deterministic stub LLM for testing without an API key.
    Reads the last user message and returns scripted responses.
    """
    last = messages[-1]["content"] if messages else ""
    last_lower = last.lower()
    # If context already shows a successful tool result (tool_history contains ✅), don't loop
    if "✅" in last:
        return json.dumps({
            "action": "final_answer",
            "answer": "I processed your request successfully."
        })

    # Reflection after error
    if "filenotfounderror" in last_lower or "reflect" in last_lower:
        return json.dumps({
            "action": "tool_call",
            "tool": "search_files",
            "args": {"keyword": "sales"}
        })

    # Destructive action scenario
    if "delete" in last_lower:
        return json.dumps({
            "action": "request_approval",
            "tool": "delete_file",
            "args": {"path": "/data/reports/q1_sales.csv"},
            "reason": "User requested deletion of Q1 sales report."
        })

    # Retry test: wrong path triggers failure, then reflection uses search_files
    if "read" in last_lower and "wrong" in last_lower:
        return json.dumps({
            "action": "tool_call",
            "tool": "read_file",
            "args": {"path": "/totally/wrong/path.csv"}
        })

    # Default: try to read a file
    if "q1" in last_lower or "sales" in last_lower:
        return json.dumps({
            "action": "tool_call",
            "tool": "read_file",
            "args": {"path": "/data/reports/q1_sales.csv"}
        })

    if "user" in last_lower or "database" in last_lower or "db" in last_lower:
        return json.dumps({
            "action": "tool_call",
            "tool": "list_table",
            "args": {"table": "users"}
        })

    return json.dumps({
        "action": "final_answer",
        "answer": "I processed your request successfully."
    })


def parse_llm_response(text: str) -> dict:
    """Extract JSON from LLM response, handling markdown fences."""
    text = text.strip()
    # Strip ```json ... ``` fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to extract first JSON object
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group())
        return {"action": "final_answer", "answer": text}


# ─────────────────────────────────────────────────────────────────────────────
# Node 1: Planner — asks LLM what to do next
# ─────────────────────────────────────────────────────────────────────────────

def planner_node(state: AgentState) -> AgentState:
    """LLM decides the next action (tool call, approval request, or final answer)."""

    # Build tool history summary for context
    tool_history_lines = []
    for msg in state["messages"]:
        if msg["role"] == "tool":
            tool_history_lines.append(f"  • {msg['content']}")
    tool_history = "\n".join(tool_history_lines) if tool_history_lines else "  (none yet)"

    # If there was a recent error, use the reflection prompt
    if state.get("tool_error") and state["retry_count"] > 0:
        user_content = REFLECTION_PROMPT.format(
            tool=state.get("planned_tool", "unknown"),
            args=state.get("planned_tool_args", {}),
            error=state["tool_error"],
        )
    else:
        user_content = CONTEXT_PROMPT.format(
            user_input=state["user_input"],
            tool_history=tool_history,
        )

    messages_for_llm = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *[m for m in state["messages"] if m["role"] in ("user", "assistant")],
        {"role": "user", "content": user_content},
    ]

    raw = call_llm(messages_for_llm)
    parsed = parse_llm_response(raw)

    # Record the LLM's reasoning in conversation history
    new_messages = state["messages"] + [{"role": "assistant", "content": raw}]

    action = parsed.get("action", "final_answer")

    if action == "tool_call":
        return {
            **state,
            "messages": new_messages,
            "planned_tool": parsed["tool"],
            "planned_tool_args": parsed.get("args", {}),
            "tool_error": None,
            "pending_approval": False,
            "approval_granted": None,
        }

    elif action == "request_approval":
        return {
            **state,
            "messages": new_messages,
            "planned_tool": parsed["tool"],
            "planned_tool_args": parsed.get("args", {}),
            "pending_approval": True,
            "approval_granted": None,
            "status": "awaiting_approval",
        }

    else:  # final_answer
        return {
            **state,
            "messages": new_messages,
            "final_answer": parsed.get("answer", "Done."),
            "status": "done",
        }


# ─────────────────────────────────────────────────────────────────────────────
# Node 2: Tool Executor — runs the tool and handles errors
# ─────────────────────────────────────────────────────────────────────────────

def tool_executor_node(state: AgentState) -> AgentState:
    """Execute the planned tool and capture success or failure."""

    tool_name = state["planned_tool"]
    tool_args = state["planned_tool_args"]

    if tool_name not in TOOL_REGISTRY:
        error_msg = f"UnknownToolError: '{tool_name}' is not a registered tool."
        return {
            **state,
            "tool_result": None,
            "tool_error": error_msg,
            "retry_count": state["retry_count"] + 1,
            "messages": state["messages"] + [
                {"role": "tool", "content": f"❌ {error_msg}"}
            ],
        }

    fn = TOOL_REGISTRY[tool_name]
    try:
        result = fn(**tool_args)
    except TypeError as e:
        result_success = False
        error_msg = f"ArgumentError: {e}"
        return {
            **state,
            "tool_result": None,
            "tool_error": error_msg,
            "retry_count": state["retry_count"] + 1,
            "messages": state["messages"] + [
                {"role": "tool", "content": f"❌ {error_msg}"}
            ],
        }

    if result.success:
        tool_log = f"✅ {tool_name}({tool_args}) → {result.data}"
        return {
            **state,
            "tool_result": result.data,
            "tool_error": None,
            "retry_count": 0,           # reset on success
            "messages": state["messages"] + [
                {"role": "tool", "content": tool_log}
            ],
        }
    else:
        tool_log = f"❌ {tool_name}({tool_args}) → ERROR: {result.error}"
        return {
            **state,
            "tool_result": None,
            "tool_error": result.error,
            "retry_count": state["retry_count"] + 1,
            "messages": state["messages"] + [
                {"role": "tool", "content": tool_log}
            ],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Node 3: HITL Gate — pause for human approval
# ─────────────────────────────────────────────────────────────────────────────

def hitl_gate_node(state: AgentState) -> AgentState:
    """
    Pause execution and request human approval.
    In production this would integrate with a ticketing/approval system.
    Here we prompt interactively via stdin (or auto-approve in test mode).
    """
    tool = state["planned_tool"]
    args = state["planned_tool_args"]

    print("\n" + "═" * 60)
    print("⚠️   HUMAN APPROVAL REQUIRED")
    print("═" * 60)
    print(f"  Action : {tool}")
    print(f"  Args   : {json.dumps(args, indent=4)}")
    print("  This is a DESTRUCTIVE operation and cannot be undone.")
    print("═" * 60)

    # In non-interactive / test mode skip the prompt
    if os.getenv("HITL_AUTO_APPROVE", "").lower() == "true":
        print("  [AUTO-APPROVED via HITL_AUTO_APPROVE=true]")
        approved = True
        reason = "auto-approved"
    elif os.getenv("HITL_AUTO_DENY", "").lower() == "true":
        print("  [AUTO-DENIED via HITL_AUTO_DENY=true]")
        approved = False
        reason = "auto-denied"
    else:
        answer = input("  Approve? (yes/no): ").strip().lower()
        approved = answer in ("yes", "y")
        reason = input("  Reason (optional): ").strip() if not approved else "human approved"

    print("═" * 60 + "\n")

    if approved:
        return {
            **state,
            "approval_granted": True,
            "approval_reason": reason,
            "pending_approval": False,
            "status": "running",
            "messages": state["messages"] + [
                {"role": "tool", "content": f"✅ HITL: '{tool}' APPROVED — {reason}"}
            ],
        }
    else:
        return {
            **state,
            "approval_granted": False,
            "approval_reason": reason,
            "pending_approval": False,
            "final_answer": f"Action '{tool}' was denied by a human reviewer. Reason: {reason}",
            "status": "done",
            "messages": state["messages"] + [
                {"role": "tool", "content": f"🚫 HITL: '{tool}' DENIED — {reason}"}
            ],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Node 4: Error handler — give up after max retries
# ─────────────────────────────────────────────────────────────────────────────

def error_handler_node(state: AgentState) -> AgentState:
    """Called when retry limit is exceeded."""
    msg = (
        f"I was unable to complete your request after {MAX_RETRIES} attempts. "
        f"Last error: {state.get('tool_error', 'unknown')}"
    )
    return {
        **state,
        "final_answer": msg,
        "status": "error",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Routing functions (edges)
# ─────────────────────────────────────────────────────────────────────────────

def route_after_planner(state: AgentState) -> Literal["tool_executor", "hitl_gate", "end"]:
    if state["status"] == "done":
        return "end"
    if state.get("pending_approval"):
        return "hitl_gate"
    # Structural HITL gate: destructive tools always require approval, even if LLM returned tool_call
    if state.get("planned_tool") in DESTRUCTIVE_TOOLS:
        return "hitl_gate"
    return "tool_executor"


def route_after_tool(state: AgentState) -> Literal["planner", "error_handler"]:
    if state.get("tool_error") and state["retry_count"] >= MAX_RETRIES:
        return "error_handler"
    return "planner"


def route_after_hitl(state: AgentState) -> Literal["tool_executor", "end"]:
    if state.get("approval_granted"):
        return "tool_executor"
    return "end"


# ─────────────────────────────────────────────────────────────────────────────
# Graph assembly
# ─────────────────────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("planner",       planner_node)
    graph.add_node("tool_executor", tool_executor_node)
    graph.add_node("hitl_gate",     hitl_gate_node)
    graph.add_node("error_handler", error_handler_node)

    # Entry point
    graph.set_entry_point("planner")

    # Conditional edges
    graph.add_conditional_edges(
        "planner",
        route_after_planner,
        {"tool_executor": "tool_executor", "hitl_gate": "hitl_gate", "end": END},
    )
    graph.add_conditional_edges(
        "tool_executor",
        route_after_tool,
        {"planner": "planner", "error_handler": "error_handler"},
    )
    graph.add_conditional_edges(
        "hitl_gate",
        route_after_hitl,
        {"tool_executor": "tool_executor", "end": END},
    )
    graph.add_edge("error_handler", END)

    return graph.compile()


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────

def run_agent(user_input: str) -> AgentState:
    """Run the agent for a given user request and return the final state."""
    app = build_graph()

    initial_state: AgentState = {
        "user_input":       user_input,
        "messages":         [{"role": "user", "content": user_input}],
        "planned_tool":     None,
        "planned_tool_args": {},
        "tool_result":      None,
        "tool_error":       None,
        "retry_count":      0,
        "reflection":       None,
        "pending_approval": False,
        "approval_granted": None,
        "approval_reason":  None,
        "final_answer":     None,
        "status":           "running",
    }

    final_state = app.invoke(initial_state)
    return final_state
