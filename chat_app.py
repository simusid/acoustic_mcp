from __future__ import annotations

import json
import os
from typing import Any

import anyio
from flask import Flask, jsonify, render_template_string, request, session
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from openai import OpenAI

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-only-secret-change-me")

SYSTEM_PROMPT = (
    "You are an acoustic DSP assistant. Use the connected MCP tools whenever the user asks for "
    "signal-processing calculations or audio file operations. Explain results clearly and briefly."
)

MCP_ALLOWED_TOOLS = [
    "tool_fftfreq",
    "tool_window_hann",
    "tool_rms",
    "tool_peak",
    "tool_db_amplitude",
    "tool_read_wav",
    "tool_write_wav",
    "tool_read_mp3",
    "tool_write_mp3",
    "tool_list_files",
]

PAGE_HTML = """
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Acoustic MCP Chat</title>
    <style>
      body {
        font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        margin: 0;
        background: #f4f6f8;
      }
      .wrap {
        max-width: 900px;
        margin: 0 auto;
        padding: 24px;
      }
      .card {
        background: white;
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.06);
      }
      .meta {
        color: #4b5563;
        font-size: 14px;
        margin-bottom: 12px;
      }
      #chat {
        min-height: 340px;
        max-height: 62vh;
        overflow-y: auto;
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 12px;
        background: #fbfdff;
      }
      .msg {
        margin-bottom: 12px;
        padding: 10px;
        border-radius: 8px;
        white-space: pre-wrap;
      }
      .user { background: #e0f2fe; }
      .assistant { background: #ecfccb; }
      .row {
        display: flex;
        gap: 8px;
        margin-top: 12px;
      }
      textarea {
        flex: 1;
        min-height: 72px;
        resize: vertical;
        border: 1px solid #d1d5db;
        border-radius: 8px;
        padding: 10px;
        font: inherit;
      }
      button {
        border: 0;
        border-radius: 8px;
        background: #1f2937;
        color: white;
        padding: 0 16px;
        cursor: pointer;
      }
      button.secondary {
        background: #6b7280;
      }
      .error {
        color: #b91c1c;
        margin-top: 8px;
        min-height: 20px;
      }
    </style>
  </head>
  <body>
    <div class="wrap">
      <div class="card">
        <div class="meta">
          Model: <code>{{ model }}</code> | Base URL: <code>{{ base_url }}</code><br />
          MCP server: <code>{{ mcp_server_url }}</code>
        </div>

        <div id="chat"></div>

        <div class="row">
          <textarea id="message" placeholder="Ask something, e.g. 'compute FFT frequencies for n=1024 at fs=16000'"></textarea>
          <button id="send">Send</button>
          <button id="reset" class="secondary">Reset</button>
        </div>

        <div id="error" class="error"></div>
      </div>
    </div>

    <script>
      const chatEl = document.getElementById('chat');
      const messageEl = document.getElementById('message');
      const sendEl = document.getElementById('send');
      const resetEl = document.getElementById('reset');
      const errorEl = document.getElementById('error');

      function append(role, text) {
        const div = document.createElement('div');
        div.className = `msg ${role}`;
        div.textContent = `${role === 'user' ? 'You' : 'Assistant'}: ${text}`;
        chatEl.appendChild(div);
        chatEl.scrollTop = chatEl.scrollHeight;
      }

      async function loadHistory() {
        const r = await fetch('/history');
        const data = await r.json();
        chatEl.innerHTML = '';
        data.history.forEach(item => append(item.role, item.content));
      }

      sendEl.addEventListener('click', async () => {
        errorEl.textContent = '';
        const message = messageEl.value.trim();
        if (!message) return;

        append('user', message);
        messageEl.value = '';
        sendEl.disabled = true;

        try {
          const r = await fetch('/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message })
          });
          const data = await r.json();
          if (!r.ok) {
            errorEl.textContent = data.error || 'Request failed';
            return;
          }
          append('assistant', data.reply);
        } catch (err) {
          errorEl.textContent = String(err);
        } finally {
          sendEl.disabled = false;
          messageEl.focus();
        }
      });

      resetEl.addEventListener('click', async () => {
        errorEl.textContent = '';
        await fetch('/reset', { method: 'POST' });
        chatEl.innerHTML = '';
      });

      loadHistory();
    </script>
  </body>
</html>
"""


def _required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _get_client_and_model() -> tuple[OpenAI, str]:
    api_key = _required_env("OPENAI_API_KEY")
    base_url = _required_env("OPENAI_BASE_URL")
    model = _required_env("OPENAI_MODEL")
    client = OpenAI(api_key=api_key, base_url=base_url)
    return client, model


def _extract_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if text:
        return text

    pieces: list[str] = []
    for item in getattr(response, "output", []) or []:
        if getattr(item, "type", "") != "message":
            continue
        for content_item in getattr(item, "content", []) or []:
            if getattr(content_item, "type", "") in {"output_text", "text"}:
                value = getattr(content_item, "text", "")
                if value:
                    pieces.append(str(value))
    return "\n".join(pieces).strip()


def _mcp_tool() -> dict[str, Any]:
    mcp_server_url = _mcp_server_url()
    return {
        "type": "mcp",
        "server_label": "acoustic_mcp",
        "server_url": mcp_server_url,
        "server_description": "Local acoustic signal-processing MCP server",
        "allowed_tools": MCP_ALLOWED_TOOLS,
        "require_approval": "never",
    }


def _mcp_server_url() -> str:
    return os.getenv("MCP_SERVER_URL", "http://127.0.0.1:8000/mcp").strip()


def _is_function_tools_only_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "tool must be 'function'" in text or 'tool must be "function"' in text


async def _list_mcp_tools_async(server_url: str) -> list[dict[str, Any]]:
    async with streamable_http_client(server_url) as (read_stream, write_stream, _):
        async with ClientSession(read_stream, write_stream) as mcp_session:
            await mcp_session.initialize()
            result = await mcp_session.list_tools()
            return [tool.model_dump(mode="json", exclude_none=True) for tool in result.tools]


def _list_mcp_tools(server_url: str) -> list[dict[str, Any]]:
    return anyio.run(_list_mcp_tools_async, server_url)


async def _call_mcp_tool_async(server_url: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    async with streamable_http_client(server_url) as (read_stream, write_stream, _):
        async with ClientSession(read_stream, write_stream) as mcp_session:
            await mcp_session.initialize()
            result = await mcp_session.call_tool(name=name, arguments=arguments)
            return result.model_dump(mode="json", exclude_none=True)


def _call_mcp_tool(server_url: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return anyio.run(_call_mcp_tool_async, server_url, name, arguments)


def _function_tools_from_mcp(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    function_tools: list[dict[str, Any]] = []
    for tool in tools:
        schema = tool.get("inputSchema")
        if not isinstance(schema, dict):
            schema = {"type": "object", "properties": {}}

        function_tools.append(
            {
                "type": "function",
                "name": tool["name"],
                "description": tool.get("description") or "",
                "parameters": schema,
                "strict": False,
            }
        )
    return function_tools


def _response_function_calls(response: Any) -> list[Any]:
    calls: list[Any] = []
    for item in getattr(response, "output", []) or []:
        if getattr(item, "type", "") == "function_call":
            calls.append(item)
    return calls


def _history_to_input(history: list[dict[str, str]]) -> list[dict[str, str]]:
    include_assistant_history = os.getenv("OPENAI_INCLUDE_ASSISTANT_HISTORY", "0").strip() == "1"
    items: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for message in history:
        role = str(message.get("role", "")).strip().lower()
        content = message.get("content", "")
        if role == "user" and isinstance(content, str) and content:
            items.append({"role": role, "content": content})
        elif include_assistant_history and role == "assistant" and isinstance(content, str) and content:
            items.append({"role": role, "content": content})
    return items


def _chat_with_remote_mcp(client: OpenAI, model: str, input_items: list[dict[str, str]]) -> Any:
    return client.responses.create(
        model=model,
        input=input_items,
        tools=[_mcp_tool()],
        tool_choice="auto",
    )


def _chat_with_function_bridge(client: OpenAI, model: str, input_items: list[dict[str, str]], max_tool_rounds: int = 8) -> Any:
    server_url = _mcp_server_url()
    mcp_tools = _list_mcp_tools(server_url)
    if not mcp_tools:
        raise RuntimeError(f"No MCP tools were discovered at {server_url}")

    function_tools = _function_tools_from_mcp(mcp_tools)
    working_input = list(input_items)
    response = None

    for _ in range(max_tool_rounds):
        response = client.responses.create(
            model=model,
            input=working_input,
            tools=function_tools,
            tool_choice="auto",
        )

        calls = _response_function_calls(response)
        if not calls:
            break

        tool_results: list[dict[str, Any]] = []
        for call in calls:
            name = getattr(call, "name", "")
            raw_args = getattr(call, "arguments", "") or "{}"
            if not name:
                continue

            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
            except json.JSONDecodeError:
                parsed_args = {}
            if not isinstance(parsed_args, dict):
                parsed_args = {}

            result = _call_mcp_tool(server_url=server_url, name=name, arguments=parsed_args)
            tool_results.append(
                {
                    "name": name,
                    "arguments": parsed_args,
                    "result": result,
                }
            )

        if not tool_results:
            break

        working_input.append(
            {
                "role": "user",
                "content": (
                    "Use these MCP tool results to continue answering the user's request:\n"
                    f"{json.dumps(tool_results)}"
                ),
            }
        )

    if response is None:
        raise RuntimeError("No response received from model")
    return response


@app.get("/")
def index() -> str:
    model = os.getenv("OPENAI_MODEL", "<unset>")
    base_url = os.getenv("OPENAI_BASE_URL", "<unset>")
    mcp_server_url = _mcp_server_url()
    return render_template_string(
        PAGE_HTML,
        model=model,
        base_url=base_url,
        mcp_server_url=mcp_server_url,
    )


@app.get("/history")
def history() -> Any:
    return jsonify({"history": session.get("history", [])})


@app.post("/reset")
def reset() -> Any:
    session["history"] = []
    session.pop("resolved_tool_mode", None)
    return jsonify({"ok": True})


@app.post("/chat")
def chat() -> Any:
    payload = request.get_json(silent=True) or {}
    user_message = str(payload.get("message", "")).strip()
    if not user_message:
        return jsonify({"error": "message is required"}), 400

    history = session.get("history", [])
    history.append({"role": "user", "content": user_message})

    try:
        client, model = _get_client_and_model()
        configured_tool_mode = os.getenv("OPENAI_TOOL_MODE", "auto").strip().lower()
        if configured_tool_mode not in {"auto", "mcp", "function"}:
            raise RuntimeError("OPENAI_TOOL_MODE must be one of: auto, mcp, function")
        input_items = _history_to_input(history)

        if configured_tool_mode == "auto":
            tool_mode = session.get("resolved_tool_mode", "auto")
        else:
            tool_mode = configured_tool_mode

        if tool_mode == "mcp":
            response = _chat_with_remote_mcp(client, model, input_items)
            if configured_tool_mode == "auto":
                session["resolved_tool_mode"] = "mcp"
        elif tool_mode == "function":
            response = _chat_with_function_bridge(client, model, input_items)
            if configured_tool_mode == "auto":
                session["resolved_tool_mode"] = "function"
        else:
            try:
                response = _chat_with_remote_mcp(client, model, input_items)
                if configured_tool_mode == "auto":
                    session["resolved_tool_mode"] = "mcp"
            except Exception as exc:
                if _is_function_tools_only_error(exc):
                    response = _chat_with_function_bridge(client, model, input_items)
                    if configured_tool_mode == "auto":
                        session["resolved_tool_mode"] = "function"
                else:
                    raise
    except Exception as exc:
        return jsonify({"error": f"OpenAI request failed: {exc}"}), 500

    reply = _extract_text(response) or "(No text response returned)"
    history.append({"role": "assistant", "content": reply})
    session["history"] = history

    return jsonify({"reply": reply, "response_id": response.id})


if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5001"))
    debug = os.getenv("FLASK_DEBUG", "0").strip() == "1"
    app.run(host=host, port=port, debug=debug)
