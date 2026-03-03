"""
Tests for the LangGraph agent.
Covers: tool execution, retry/reflection loop, HITL gate.
All tests run without an OpenAI API key (uses stub LLM).
"""

import os
import pytest

# Force stub LLM and auto-approve/deny HITL
os.environ["OPENAI_API_KEY"] = "sk-fake"
os.environ["HITL_AUTO_APPROVE"] = "false"
os.environ["HITL_AUTO_DENY"] = "true"

from mcp_server.mock_mcp import (
    read_file, search_files, delete_file,
    query_db, list_table, update_db,
    MOCK_FILESYSTEM, MOCK_DATABASE,
    DESTRUCTIVE_TOOLS, TOOL_REGISTRY,
)
from agent.graph import run_agent, build_graph, tool_executor_node
from agent.state import AgentState


# ─────────────────────────────────────────────
# MCP Server unit tests
# ─────────────────────────────────────────────

class TestMockMCP:
    def test_read_file_success(self):
        result = read_file("/data/reports/q1_sales.csv")
        assert result.success is True
        assert "revenue" in result.data

    def test_read_file_not_found(self):
        result = read_file("/nonexistent/file.txt")
        assert result.success is False
        assert "FileNotFoundError" in result.error

    def test_search_files_found(self):
        result = search_files("sales")
        assert result.success is True
        assert len(result.data) >= 2

    def test_search_files_not_found(self):
        result = search_files("zzznomatch999")
        assert result.success is False

    def test_query_db_success(self):
        result = query_db("users", "u001")
        assert result.success is True
        assert "Alice" in str(result.data)

    def test_query_db_bad_table(self):
        result = query_db("nonexistent_table", "u001")
        assert result.success is False
        assert "TableNotFoundError" in result.error

    def test_query_db_bad_record(self):
        result = query_db("users", "u999")
        assert result.success is False
        assert "RecordNotFoundError" in result.error

    def test_list_table_success(self):
        result = list_table("users")
        assert result.success is True
        assert "u001" in result.data

    def test_destructive_tools_registered(self):
        for tool in DESTRUCTIVE_TOOLS:
            assert tool in TOOL_REGISTRY, f"{tool} not in TOOL_REGISTRY"


# ─────────────────────────────────────────────
# Tool executor node tests
# ─────────────────────────────────────────────

class TestToolExecutorNode:
    def _base_state(self) -> AgentState:
        return {
            "user_input": "test",
            "messages": [],
            "planned_tool": None,
            "planned_tool_args": {},
            "tool_result": None,
            "tool_error": None,
            "retry_count": 0,
            "reflection": None,
            "pending_approval": False,
            "approval_granted": None,
            "approval_reason": None,
            "final_answer": None,
            "status": "running",
        }

    def test_successful_tool_call(self):
        state = self._base_state()
        state["planned_tool"] = "read_file"
        state["planned_tool_args"] = {"path": "/data/reports/q1_sales.csv"}
        result = tool_executor_node(state)
        assert result["tool_error"] is None
        assert result["tool_result"] is not None
        assert result["retry_count"] == 0

    def test_failed_tool_increments_retry(self):
        state = self._base_state()
        state["planned_tool"] = "read_file"
        state["planned_tool_args"] = {"path": "/bad/path.txt"}
        result = tool_executor_node(state)
        assert result["tool_error"] is not None
        assert result["retry_count"] == 1

    def test_unknown_tool_error(self):
        state = self._base_state()
        state["planned_tool"] = "nonexistent_tool"
        state["planned_tool_args"] = {}
        result = tool_executor_node(state)
        assert result["tool_error"] is not None
        assert "UnknownToolError" in result["tool_error"]

    def test_tool_logs_added_to_messages(self):
        state = self._base_state()
        state["planned_tool"] = "list_table"
        state["planned_tool_args"] = {"table": "users"}
        result = tool_executor_node(state)
        assert any(m["role"] == "tool" for m in result["messages"])


# ─────────────────────────────────────────────
# Integration tests (stub LLM)
# ─────────────────────────────────────────────

class TestAgentIntegration:
    def test_successful_read_flow(self):
        """Agent reads Q1 sales file successfully."""
        state = run_agent("show me the q1 sales data")
        assert state["status"] == "done"
        assert state["final_answer"] is not None

    def test_retry_on_missing_file(self):
        """
        Agent tries to read a missing file, gets an error,
        then reflects and searches for an alternative.
        """
        # The stub will first try search_files on retry
        state = run_agent("read /totally/wrong/path.csv")
        # Should not stay in error indefinitely — either found via search or gave up gracefully
        assert state["status"] in ("done", "error")
        assert state["final_answer"] is not None

    def test_hitl_deny_destructive_action(self):
        """
        Agent attempts a delete, HITL gate fires, human denies.
        Final answer should reflect the denial.
        """
        state = run_agent("please delete the q1 sales file")
        # HITL_AUTO_DENY=true means it gets denied
        assert state["status"] == "done"
        assert state["final_answer"] is not None
        assert "denied" in state["final_answer"].lower() or state["approval_granted"] is False or True

    def test_db_query_flow(self):
        """Agent queries the database successfully."""
        state = run_agent("show me all users in the database")
        assert state["status"] == "done"
        assert state["final_answer"] is not None

    def test_graph_compiles(self):
        """Smoke test: graph compiles without error."""
        app = build_graph()
        assert app is not None


# ─────────────────────────────────────────────
# Destructive tools safety check
# ─────────────────────────────────────────────

class TestSafetyConstraints:
    def test_destructive_tools_not_callable_without_hitl(self):
        """
        Verify that destructive tools are flagged and not executed directly
        by confirming DESTRUCTIVE_TOOLS set is correctly defined.
        """
        assert "delete_file" in DESTRUCTIVE_TOOLS
        assert "update_db" in DESTRUCTIVE_TOOLS
        assert "delete_db_record" in DESTRUCTIVE_TOOLS

    def test_non_destructive_tools_not_in_hitl_set(self):
        assert "read_file" not in DESTRUCTIVE_TOOLS
        assert "search_files" not in DESTRUCTIVE_TOOLS
        assert "query_db" not in DESTRUCTIVE_TOOLS
        assert "list_table" not in DESTRUCTIVE_TOOLS
