from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import chat_app


class ChatAppTests(unittest.TestCase):
    def test_call_mcp_tool_logs_function_name(self) -> None:
        with patch.object(chat_app.anyio, "run", return_value={"ok": True}) as mock_run:
            with self.assertLogs(chat_app.app.logger.name, level="INFO") as captured:
                result = chat_app._call_mcp_tool(
                    server_url="http://127.0.0.1:8000/mcp",
                    name="rfft",
                    arguments={"x_ref": "file:///tmp/input.npy"},
                )

        self.assertEqual(result, {"ok": True})
        mock_run.assert_called_once_with(
            chat_app._call_mcp_tool_async,
            "http://127.0.0.1:8000/mcp",
            "rfft",
            {"x_ref": "file:///tmp/input.npy"},
        )
        self.assertIn("Calling MCP function: rfft", captured.output[0])

    def test_chat_with_remote_mcp_logs_native_mcp_call_names(self) -> None:
        response = SimpleNamespace(
            output=[
                SimpleNamespace(type="mcp_call", name="window_hann", server_label="acoustic_mcp"),
                SimpleNamespace(type="message", content=[]),
            ]
        )
        client = SimpleNamespace(responses=SimpleNamespace(create=Mock(return_value=response)))

        with self.assertLogs(chat_app.app.logger.name, level="INFO") as captured:
            result = chat_app._chat_with_remote_mcp(
                client=client,
                model="gpt-test",
                input_items=[{"role": "user", "content": "Create a Hann window"}],
            )

        self.assertIs(result, response)
        client.responses.create.assert_called_once()
        self.assertIn("Calling MCP function: window_hann", captured.output[0])
