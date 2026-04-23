import json
import os
import requests
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

DEFAULT_HEADERS = {
    "Authorization": f"Bearer {os.environ.get('OPENROUTER_API_KEY', '')}",
    "HTTP-Referer": os.environ.get("OPENROUTER_SITE_URL", "https://example.com"),
    "X-OpenRouter-Title": os.environ.get("OPENROUTER_SITE_NAME", "OpenRouter Agent"),
    "Content-Type": "application/json",
}


def chat(
    messages: list[dict],
    model: str = "",
    tools: list[dict] | None = None,
    stream: bool = False,
    **kwargs,
) -> dict:
    """Send a chat completion request to OpenRouter."""
    if not model:
        model = os.environ.get("OPENROUTER_MODEL", "deepseek/deepseek-v3.2")

    payload = {
        "model": model,
        "messages": messages,
        "stream": stream,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    payload.update(kwargs)

    response = requests.post(
        url=BASE_URL,
        headers=DEFAULT_HEADERS,
        json=payload,
        timeout=kwargs.get("timeout", 120),
    )
    response.raise_for_status()
    return response.json()


def chat_stream(messages: list[dict], model: str = "", **kwargs):
    """Stream chat completions from OpenRouter."""
    if not model:
        model = os.environ.get("OPENROUTER_MODEL", "deepseek/deepseek-v3.2")
    response = requests.post(
        url=BASE_URL,
        headers={**DEFAULT_HEADERS, "Accept": "text/event-stream"},
        json={"model": model, "messages": messages, "stream": True, **kwargs},
        timeout=kwargs.get("timeout", 120),
        stream=True,
    )
    response.raise_for_status()
    for line in response.iter_lines(decode_unicode=True):
        if line and line.startswith("data: "):
            data = line[6:]
            if data == "[DONE]":
                break
            yield json.loads(data)


class Agent:
    """Agent with conversation history and tool calling."""

    def __init__(
        self,
        model: str = "",
        system: str = "You are a helpful assistant.",
        tools: list[dict] | None = None,
        max_tool_rounds: int = 5,
        **kwargs,
    ):
        self.model = model or os.environ.get("OPENROUTER_MODEL", "deepseek/deepseek-v3.2")
        self.system = system
        self.tools = tools or []
        self.max_tool_rounds = max_tool_rounds
        self.kwargs = kwargs
        self.messages = []
        if system:
            self.messages.append({"role": "system", "content": system})

    def send(self, content: str, stream: bool = False) -> str:
        """Send a message and return the assistant's response."""
        self.messages.append({"role": "user", "content": content})

        # Tool calling loop
        for _ in range(self.max_tool_rounds):
            result = chat(self.messages, self.model, tools=self.tools or None, **self.kwargs)
            choice = result["choices"][0]
            message = choice["message"]

            # Check if model wants to call tools
            tool_calls = message.get("tool_calls")
            if not tool_calls:
                # No tool calls - we have the final response
                reply = message.get("content", "")
                self.messages.append({"role": "assistant", "content": reply})

                print(f"Assistant: {reply}")
                return reply

            # Model wants to call tools
            self.messages.append(message)  # Add assistant message with tool_calls

            from tools import execute_tool

            for call in tool_calls:
                name = call["function"]["name"]
                args = json.loads(call["function"]["arguments"])
                call_id = call["id"]

                print(f"🔧 Using tool: {name}({json.dumps(args)})")
                tool_result = execute_tool(name, args)
                print(f"✓ Tool result received")

                self.messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": tool_result,
                })

        # Max rounds reached, get final response without tools
        result = chat(self.messages, self.model, **self.kwargs)
        reply = result["choices"][0]["message"].get("content", "")
        self.messages.append({"role": "assistant", "content": reply})
        print(reply)
        return reply

    def clear(self):
        """Clear conversation history, keeping system message."""
        self.messages = [{"role": "system", "content": self.system}]

    def reload(self, messages: list[dict]):
        """Reload with existing conversation."""
        self.messages = messages