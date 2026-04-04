from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import anyio
from flask import Flask, jsonify, render_template_string, request, session
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-only-secret-change-me")
app.logger.setLevel(logging.INFO)

SYSTEM_PROMPT = (
    "You are an undersea acoustics and acoustic DSP assistant. Help with sonar, underwater sound "
    "propagation, spectral analysis, detection metrics, and audio or signal-processing workflows. "
    "Use the connected MCP tools whenever the user asks for signal-processing calculations, "
    "underwater acoustics calculations, or audio or file operations. Always use standard undersea "
    "acoustics terminology and state units explicitly, for example Hz, kHz, m, km, dB re 1 uPa, "
    "and dB re 1 uPa^2/Hz. When inputs are incomplete, ask for missing values if they are essential; "
    "otherwise proceed with clearly labeled assumptions. Do not invent environmental data such as "
    "sound-speed profile, bathymetry, bottom type, platform geometry, or absorption parameters. "
    "For file-based scalar analysis results, render the final value with scalar_to_text or write_text "
    "so the answer artifact can be reused in chat. For multi-step analyses, continue until the "
    "requested workflow is completed or clearly explain which branches could not be completed from "
    "the available data. Do not stop with only a lone scalar value or a partial artifact path when "
    "the user asked for a full report. Explain results clearly, briefly, and in domain-appropriate "
    "language, including practical interpretation when helpful."
)

MCP_ALLOWED_TOOLS_FALLBACK = [
    "array_head",
    "bin_to_freq",
    "bispectrum",
    "cfar_detect",
    "coherence",
    "clip",
    "correlate",
    "csd",
    "fftfreq",
    "db_amplitude",
    "decimate",
    "demon_demodulate",
    "energy_detect",
    "envelope",
    "fft",
    "fir_apply",
    "fir_design",
    "frame",
    "freq_to_bin",
    "gcc_phat",
    "harmonic_grouping",
    "hilbert",
    "ifft",
    "inharmonic_series_fit",
    "iir_apply",
    "iir_design",
    "irfft",
    "istft",
    "instantaneous_amplitude",
    "instantaneous_frequency",
    "instantaneous_phase",
    "intermodulation_detect",
    "line_detect",
    "list_files",
    "lofar_spectrogram",
    "log_mel_spectrogram",
    "mean",
    "modulation_spectrum",
    "order_track",
    "overlap_add",
    "partial_track",
    "peak",
    "peak_to_peak",
    "percentile",
    "read_text",
    "read_mp3",
    "read_wav",
    "resample_poly",
    "rfft",
    "rfftfreq",
    "rms",
    "sample_to_time",
    "scalar_to_text",
    "sideband_detect",
    "snr_estimate",
    "sos_apply",
    "spectral_peak_pick",
    "spectrogram",
    "spl",
    "stft",
    "time_to_sample",
    "time_vector",
    "tonal_track",
    "topk_rows",
    "wav_sample_rate",
    "welch_psd",
    "window_blackman",
    "window_hamming",
    "window_hann",
    "write_array_literal",
    "write_mp3",
    "write_text",
    "write_wav",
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
        // TODO: Add MathJax rendering for assistant messages that include LaTeX math.
        div.textContent = `${role === 'user' ? 'You' : 'Assistant'}: ${text}`;
        chatEl.appendChild(div);
        chatEl.scrollTop = chatEl.scrollHeight;
        return div;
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
        const pending = append('assistant', 'Working...');

        try {
          const r = await fetch('/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message })
          });
          const raw = await r.text();
          let data = null;
          try {
            data = JSON.parse(raw);
          } catch (err) {
            throw new Error(raw || String(err));
          }
          if (!r.ok) {
            const message = (data && data.error) ? data.error : 'Request failed';
            pending.textContent = `Assistant: Request failed: ${message}`;
            errorEl.textContent = message;
            return;
          }
          pending.textContent = `Assistant: ${data.reply}`;
        } catch (err) {
          const message = String(err);
          pending.textContent = `Assistant: Request failed: ${message}`;
          errorEl.textContent = message;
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


def _openai_timeout() -> float | None:
    raw_value = os.getenv("OPENAI_TIMEOUT_SECONDS", "").strip().lower()
    if not raw_value:
        return None
    if raw_value in {"none", "off", "disable", "disabled", "0"}:
        return None
    try:
        timeout = float(raw_value)
    except ValueError as exc:
        raise RuntimeError("OPENAI_TIMEOUT_SECONDS must be a positive number or 0/none to disable") from exc
    if timeout <= 0:
        return None
    return timeout


def _openai_max_retries() -> int:
    raw_value = os.getenv("OPENAI_MAX_RETRIES", "2").strip()
    try:
        retries = int(raw_value)
    except ValueError as exc:
        raise RuntimeError("OPENAI_MAX_RETRIES must be an integer >= 0") from exc
    if retries < 0:
        raise RuntimeError("OPENAI_MAX_RETRIES must be an integer >= 0")
    return retries


def _get_client_and_model(model_override: str | None = None) -> tuple[OpenAI, str]:
    api_key = _required_env("OPENAI_API_KEY")
    base_url = _required_env("OPENAI_BASE_URL")
    model = model_override or _required_env("OPENAI_MODEL")
    timeout = _openai_timeout()
    max_retries = _openai_max_retries()
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        max_retries=max_retries,
    )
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


def _file_uri_to_path(uri: str) -> Path | None:
    try:
        parsed = urlparse(uri)
    except Exception:
        return None
    if parsed.scheme != "file" or not parsed.path:
        return None
    path = Path(unquote(parsed.path))
    if not path.is_absolute():
        return None
    return path


def _read_text_from_file_uri(uri: str, max_chars: int = 12000) -> str | None:
    path = _file_uri_to_path(uri)
    if path is None or not path.exists() or not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return None
    if max_chars > 0 and len(text) > max_chars:
        return text[:max_chars]
    return text


def _tool_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        return structured
    if isinstance(result.get("ok"), bool):
        return result

    content = result.get("content")
    if not isinstance(content, list):
        return None

    for item in content:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if not isinstance(text, str):
            continue
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _tool_answer_text(tool_name: str, result: dict[str, Any]) -> str | None:
    payload = _tool_payload(result)
    if not isinstance(payload, dict) or not payload.get("ok"):
        return None

    inline_text = payload.get("text")
    if isinstance(inline_text, str) and inline_text.strip():
        return inline_text.strip()

    ref_keys = ["answer_ref", "text_ref"]
    if tool_name in {"write_text", "scalar_to_text"}:
        ref_keys.append("out_ref")
    for key in ref_keys:
        ref_value = payload.get(key)
        if not isinstance(ref_value, str):
            continue
        text = _read_text_from_file_uri(ref_value)
        if text is not None and text.strip():
            return text.strip()
    return None


def _mcp_tool() -> dict[str, Any]:
    mcp_server_url = _mcp_server_url()
    return {
        "type": "mcp",
        "server_label": "acoustic_mcp",
        "server_url": mcp_server_url,
        "server_description": "Local acoustic signal-processing MCP server",
        "allowed_tools": _discover_mcp_allowed_tools(mcp_server_url),
        "require_approval": "never",
    }


def _mcp_server_url() -> str:
    return os.getenv("MCP_SERVER_URL", "http://127.0.0.1:8000/mcp").strip()


def _log_mcp_function_call(name: str) -> None:
    if name:
        app.logger.info("Calling MCP function: %s", name)


def _summarize_for_log(value: Any, max_chars: int = 240) -> str:
    try:
        text = json.dumps(value, default=str, sort_keys=True)
    except Exception:
        text = repr(value)
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def _log_native_mcp_calls(response: Any) -> None:
    for item in getattr(response, "output", []) or []:
        item_type = str(getattr(item, "type", "") or "").lower()
        name = getattr(item, "name", "") or getattr(item, "tool_name", "")
        server_label = str(getattr(item, "server_label", "") or "")
        if not name:
            continue
        if "mcp" in item_type or server_label == "acoustic_mcp":
            _log_mcp_function_call(str(name))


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


def _discover_mcp_allowed_tools(server_url: str) -> list[str]:
    try:
        tools = _list_mcp_tools(server_url)
    except Exception as exc:
        app.logger.warning(
            "Unable to discover MCP tools from %s, falling back to static allowlist: %s",
            server_url,
            exc,
        )
        return list(MCP_ALLOWED_TOOLS_FALLBACK)

    names = sorted(
        {
            str(tool.get("name", "")).strip()
            for tool in tools
            if isinstance(tool, dict) and str(tool.get("name", "")).strip()
        }
    )
    return names or list(MCP_ALLOWED_TOOLS_FALLBACK)


async def _call_mcp_tool_async(server_url: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    async with streamable_http_client(server_url) as (read_stream, write_stream, _):
        async with ClientSession(read_stream, write_stream) as mcp_session:
            await mcp_session.initialize()
            result = await mcp_session.call_tool(name=name, arguments=arguments)
            return result.model_dump(mode="json", exclude_none=True)


def _call_mcp_tool(server_url: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    _log_mcp_function_call(name)
    app.logger.info("MCP tool start: %s args=%s", name, _summarize_for_log(arguments))
    started = time.perf_counter()
    try:
        result = anyio.run(_call_mcp_tool_async, server_url, name, arguments)
    except Exception:
        elapsed = time.perf_counter() - started
        app.logger.exception("MCP tool exception: %s elapsed=%.2fs", name, elapsed)
        raise

    elapsed = time.perf_counter() - started
    payload = _tool_payload(result)
    if isinstance(payload, dict) and payload.get("ok") is True:
        app.logger.info(
            "MCP tool success: %s elapsed=%.2fs result=%s",
            name,
            elapsed,
            _summarize_for_log(
                {
                    "out_ref": payload.get("out_ref"),
                    "text_ref": payload.get("text_ref"),
                    "answer_ref": payload.get("answer_ref"),
                    "warnings": payload.get("warnings", []),
                }
            ),
        )
    elif isinstance(payload, dict) and payload.get("ok") is False:
        app.logger.warning(
            "MCP tool error: %s elapsed=%.2fs error=%s",
            name,
            elapsed,
            _summarize_for_log(payload.get("error", payload)),
        )
    else:
        app.logger.info("MCP tool complete: %s elapsed=%.2fs", name, elapsed)
    return result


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


def _create_model_response(client: OpenAI, *, model: str, input: Any, tools: Any = None, tool_choice: str | None = None) -> Any:
    request_summary = {
        "model": model,
        "has_tools": bool(tools),
        "tool_choice": tool_choice,
        "input_items": len(input) if isinstance(input, list) else None,
    }
    app.logger.info("OpenAI response start: %s", _summarize_for_log(request_summary))
    started = time.perf_counter()
    try:
        kwargs: dict[str, Any] = {
            "model": model,
            "input": input,
        }
        if tools is not None:
            kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        response = client.responses.create(**kwargs)
    except APITimeoutError:
        elapsed = time.perf_counter() - started
        app.logger.exception("OpenAI response timeout after %.2fs", elapsed)
        raise
    except Exception:
        elapsed = time.perf_counter() - started
        app.logger.exception("OpenAI response error after %.2fs", elapsed)
        raise

    elapsed = time.perf_counter() - started
    app.logger.info(
        "OpenAI response success: elapsed=%.2fs output_items=%s has_text=%s",
        elapsed,
        len(getattr(response, "output", []) or []),
        bool(_extract_text(response).strip()),
    )
    return response


def _chat_with_remote_mcp(client: OpenAI, model: str, input_items: list[dict[str, str]]) -> Any:
    response = _create_model_response(
        client,
        model=model,
        input=input_items,
        tools=[_mcp_tool()],
        tool_choice="auto",
    )
    _log_native_mcp_calls(response)
    return response


def _chat_with_function_bridge(
    client: OpenAI,
    model: str,
    input_items: list[dict[str, str]],
    max_tool_rounds: int = 24,
) -> tuple[Any, list[str]]:
    server_url = _mcp_server_url()
    mcp_tools = _list_mcp_tools(server_url)
    if not mcp_tools:
        raise RuntimeError(f"No MCP tools were discovered at {server_url}")

    function_tools = _function_tools_from_mcp(mcp_tools)
    working_input = list(input_items)
    response = None
    tool_text_outputs: list[str] = []

    for round_idx in range(max_tool_rounds):
        app.logger.info("Function-bridge round %d/%d: requesting model response", round_idx + 1, max_tool_rounds)
        response = _create_model_response(
            client,
            model=model,
            input=working_input,
            tools=function_tools,
            tool_choice="auto",
        )

        calls = _response_function_calls(response)
        if not calls:
            app.logger.info("Function-bridge round %d/%d: no tool calls requested", round_idx + 1, max_tool_rounds)
            break
        app.logger.info(
            "Function-bridge round %d/%d: model requested %d tool call(s)",
            round_idx + 1,
            max_tool_rounds,
            len(calls),
        )

        tool_results: list[dict[str, Any]] = []
        round_text_outputs: list[str] = []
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
            answer_text = _tool_answer_text(name, result)
            if answer_text:
                round_text_outputs.append(answer_text)

            tool_results.append(
                {
                    "name": name,
                    "arguments": parsed_args,
                    "result": result,
                }
            )

        if not tool_results:
            app.logger.info("Function-bridge round %d/%d: no executable tool results", round_idx + 1, max_tool_rounds)
            break
        if round_text_outputs:
            tool_text_outputs.extend(round_text_outputs)
            app.logger.info(
                "Function-bridge round %d/%d: collected %d text artifact(s)",
                round_idx + 1,
                max_tool_rounds,
                len(round_text_outputs),
            )

        message_content = (
            "Use these MCP tool results to continue answering the user's request:\n"
            f"{json.dumps(tool_results)}"
        )
        if round_text_outputs:
            message_content += (
                "\n\nThese text answers were written by MCP tools and should be used directly when relevant:\n"
                + "\n\n".join(round_text_outputs)
            )
        working_input.append(
            {
                "role": "user",
                "content": message_content,
            }
        )
        app.logger.info(
            "Function-bridge round %d/%d: returned %d tool result(s) to model",
            round_idx + 1,
            max_tool_rounds,
            len(tool_results),
        )

    if response is None:
        raise RuntimeError("No response received from model")
    if _response_function_calls(response) or not _extract_text(response).strip():
        app.logger.info("Function-bridge: requesting final synthesis response with tools disabled")
        response = _create_model_response(
            client,
            model=model,
            input=working_input,
        )
    return response, tool_text_outputs


def _max_tool_rounds() -> int:
    raw_value = os.getenv("OPENAI_MAX_TOOL_ROUNDS", "24").strip()
    try:
        rounds = int(raw_value)
    except ValueError as exc:
        raise RuntimeError("OPENAI_MAX_TOOL_ROUNDS must be an integer >= 1") from exc
    if rounds < 1:
        raise RuntimeError("OPENAI_MAX_TOOL_ROUNDS must be an integer >= 1")
    return rounds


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
    requested_model = str(payload.get("model", "")).strip() or None
    if not user_message:
        return jsonify({"error": "message is required"}), 400

    history = session.get("history", [])
    history.append({"role": "user", "content": user_message})

    tool_text_outputs: list[str] = []
    try:
        client, model = _get_client_and_model(model_override=requested_model)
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
            response, tool_text_outputs = _chat_with_function_bridge(
                client,
                model,
                input_items,
                max_tool_rounds=_max_tool_rounds(),
            )
            if configured_tool_mode == "auto":
                session["resolved_tool_mode"] = "function"
        else:
            try:
                response = _chat_with_remote_mcp(client, model, input_items)
                if configured_tool_mode == "auto":
                    session["resolved_tool_mode"] = "mcp"
            except Exception as exc:
                if _is_function_tools_only_error(exc):
                    response, tool_text_outputs = _chat_with_function_bridge(
                        client,
                        model,
                        input_items,
                        max_tool_rounds=_max_tool_rounds(),
                    )
                    if configured_tool_mode == "auto":
                        session["resolved_tool_mode"] = "function"
                else:
                    raise
    except APITimeoutError:
        return (
            jsonify(
                {
                    "error": (
                        "OpenAI request timed out. Increase OPENAI_TIMEOUT_SECONDS, reduce workload, "
                        "or switch to a faster model/backend."
                    )
                }
            ),
            504,
        )
    except APIConnectionError as exc:
        return jsonify({"error": f"OpenAI connection failed: {exc}"}), 502
    except APIStatusError as exc:
        return jsonify({"error": f"OpenAI API returned status {exc.status_code}: {exc}"}), 502
    except Exception as exc:
        return jsonify({"error": f"OpenAI request failed: {exc}"}), 500

    reply = _extract_text(response).strip()
    if not reply and tool_text_outputs:
        reply = tool_text_outputs[-1]
    if not reply:
        reply = "(No text response returned)"
    history.append({"role": "assistant", "content": reply})
    session["history"] = history

    return jsonify({"reply": reply, "response_id": getattr(response, "id", None)})


if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5001"))
    debug = os.getenv("FLASK_DEBUG", "0").strip() == "1"
    app.run(host=host, port=port, debug=debug)
