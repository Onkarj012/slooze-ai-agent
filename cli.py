#!/usr/bin/env python3
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

sys.path.insert(0, str(Path(__file__).parent))
from agent import Agent
from tools import TOOLS

SYSTEM_PROMPT = os.environ.get(
    "SYSTEM_PROMPT",
    "You are a helpful assistant with access to web search and PDF reading tools. "
    "Use web_search when you need current information. Use read_pdf when asked about a PDF file.",
)

MODEL = os.environ.get("OPENROUTER_MODEL", "deepseek/deepseek-v3.2")


def main():
    agent = Agent(model=MODEL, system=SYSTEM_PROMPT, tools=TOOLS)
    print(f"Model: {MODEL}\nType your message (Ctrl+C or 'exit' to quit):\n")

    try:
        while True:
            try:
                user_input = input("You: ").strip()
            except EOFError:
                break

            if not user_input:
                continue

            if user_input.lower() in ("exit", "quit", "q"):
                break

            if user_input.lower() == "clear":
                agent.clear()
                print("Conversation cleared.\n")
                continue

            agent.send(user_input)

    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()