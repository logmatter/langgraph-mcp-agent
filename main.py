"""
Main entry point — run the agent from the command line.

Usage:
  python main.py "show me the q1 sales report"
  python main.py "delete the q1 sales file"
  python main.py "read /nonexistent/path.csv"   # triggers retry loop
"""

import sys
import json
import os
from dotenv import load_dotenv

load_dotenv()

from agent.graph import run_agent


def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py \"<your request>\"")
        sys.exit(1)

    user_input = " ".join(sys.argv[1:])
    print(f"\n🤖 Agent starting...\n   Request: {user_input}\n")
    print("─" * 60)

    final_state = run_agent(user_input)

    print("─" * 60)
    print("\n📋 Execution trace:")
    for msg in final_state["messages"]:
        role_icon = {"user": "👤", "assistant": "🤖", "tool": "🔧"}.get(msg["role"], "•")
        # Pretty-print assistant JSON responses
        content = msg["content"]
        if msg["role"] == "assistant":
            try:
                parsed = json.loads(content)
                content = json.dumps(parsed, indent=2)
            except Exception:
                pass
        print(f"\n  {role_icon} [{msg['role'].upper()}]\n  {content}")

    print("\n" + "═" * 60)
    print(f"  Status : {final_state['status'].upper()}")
    print(f"  Answer : {final_state['final_answer']}")
    if final_state.get("retry_count", 0) > 0:
        print(f"  Retries: {final_state['retry_count']}")
    print("═" * 60 + "\n")


if __name__ == "__main__":
    main()
