from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from openai import APITimeoutError

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import chat_app


class ChatAppTests(unittest.TestCase):
    def test_openai_timeout_allows_disable_and_numeric_values(self) -> None:
        with patch.dict(chat_app.os.environ, {"OPENAI_TIMEOUT_SECONDS": "0"}, clear=False):
            self.assertIsNone(chat_app._openai_timeout())

        with patch.dict(chat_app.os.environ, {"OPENAI_TIMEOUT_SECONDS": "900"}, clear=False):
            self.assertEqual(chat_app._openai_timeout(), 900.0)

    def test_chat_route_returns_clear_timeout_error(self) -> None:
        with patch.object(chat_app, "_get_client_and_model", return_value=(object(), "gpt-test")):
            with patch.object(chat_app, "_chat_with_remote_mcp", side_effect=APITimeoutError(request=None)):
                with patch.dict(chat_app.os.environ, {"OPENAI_TOOL_MODE": "mcp"}, clear=False):
                    with chat_app.app.test_client() as client:
                        result = client.post("/chat", json={"message": "Analyze this file"})

        self.assertEqual(result.status_code, 504)
        payload = result.get_json()
        self.assertIn("timed out", payload["error"].lower())

    def test_chat_route_allows_missing_response_id(self) -> None:
        response = SimpleNamespace(output_text="Completed analysis", output=[])

        with patch.object(chat_app, "_get_client_and_model", return_value=(object(), "gpt-test")):
            with patch.object(chat_app, "_chat_with_remote_mcp", return_value=response):
                with patch.dict(chat_app.os.environ, {"OPENAI_TOOL_MODE": "mcp"}, clear=False):
                    with chat_app.app.test_client() as client:
                        result = client.post("/chat", json={"message": "Analyze this file"})

        self.assertEqual(result.status_code, 200)
        payload = result.get_json()
        self.assertEqual(payload["reply"], "Completed analysis")
        self.assertIsNone(payload["response_id"])

    def test_get_client_and_model_prefers_request_override_without_mutating_environment(self) -> None:
        with patch.dict(
            chat_app.os.environ,
            {
                "OPENAI_API_KEY": "test-key",
                "OPENAI_BASE_URL": "http://localhost:1234/v1",
                "OPENAI_MODEL": "gpt-env",
            },
            clear=False,
        ):
            with patch.object(chat_app, "OpenAI", return_value=object()) as mock_openai:
                client, model = chat_app._get_client_and_model(model_override="gpt-override")
            self.assertEqual(chat_app.os.environ["OPENAI_MODEL"], "gpt-env")

        self.assertEqual(model, "gpt-override")
        self.assertIsNotNone(client)
        mock_openai.assert_called_once()

    def test_chat_route_model_override_flows_through_function_tool_processing(self) -> None:
        final_response = SimpleNamespace(output_text="Override reply", output=[], id="resp_123")

        with patch.dict(
            chat_app.os.environ,
            {
                "OPENAI_MODEL": "gpt-env",
                "OPENAI_TOOL_MODE": "function",
            },
            clear=False,
        ):
            with patch.object(chat_app, "_get_client_and_model", return_value=(object(), "gpt-request")) as mock_get:
                with patch.object(
                    chat_app,
                    "_chat_with_function_bridge",
                    return_value=(final_response, []),
                ) as mock_function_bridge:
                    with chat_app.app.test_client() as client:
                        result = client.post(
                            "/chat",
                            json={"message": "Analyze this file", "model": "gpt-request"},
                        )
                    self.assertEqual(chat_app.os.environ["OPENAI_MODEL"], "gpt-env")

        self.assertEqual(result.status_code, 200)
        payload = result.get_json()
        self.assertEqual(payload["reply"], "Override reply")
        mock_get.assert_called_once_with(model_override="gpt-request")
        self.assertEqual(mock_function_bridge.call_args.args[1], "gpt-request")

    def test_mcp_tool_uses_discovered_tool_catalog(self) -> None:
        discovered = [{"name": "wav_sample_rate"}, {"name": "lofar_spectrogram"}, {"name": "cfar_detect"}]

        with patch.object(chat_app, "_list_mcp_tools", return_value=discovered):
            tool = chat_app._mcp_tool()

        self.assertEqual(tool["allowed_tools"], ["cfar_detect", "lofar_spectrogram", "wav_sample_rate"])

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
        self.assertTrue(any("MCP tool start: rfft" in line for line in captured.output))
        self.assertTrue(any("MCP tool success: rfft" in line for line in captured.output))

    def test_chat_with_remote_mcp_logs_native_mcp_call_names(self) -> None:
        response = SimpleNamespace(
            output=[
                SimpleNamespace(type="mcp_call", name="window_hann", server_label="acoustic_mcp"),
                SimpleNamespace(type="message", content=[]),
            ]
        )
        client = SimpleNamespace(responses=SimpleNamespace(create=Mock(return_value=response)))

        with patch.object(chat_app, "_discover_mcp_allowed_tools", return_value=["window_hann"]):
            with self.assertLogs(chat_app.app.logger.name, level="INFO") as captured:
                result = chat_app._chat_with_remote_mcp(
                    client=client,
                    model="gpt-test",
                    input_items=[{"role": "user", "content": "Create a Hann window"}],
                )

        self.assertIs(result, response)
        client.responses.create.assert_called_once()
        self.assertTrue(any("Calling MCP function: window_hann" in line for line in captured.output))

    def test_chat_with_function_bridge_requests_final_synthesis_after_tool_budget(self) -> None:
        tool_only_response = SimpleNamespace(
            output=[SimpleNamespace(type="function_call", name="peak", arguments='{"x_ref":"file:///tmp/x.npy"}')],
            output_text="",
            id="resp_tool",
        )
        final_response = SimpleNamespace(
            output=[],
            output_text="Full analysis report",
            id="resp_final",
        )
        create = Mock(side_effect=[tool_only_response, final_response])
        client = SimpleNamespace(responses=SimpleNamespace(create=create))

        with patch.object(chat_app, "_list_mcp_tools", return_value=[{"name": "peak", "inputSchema": {"type": "object"}}]):
            with patch.object(chat_app, "_call_mcp_tool", return_value={"ok": True, "value": 1.0}):
                response, tool_text_outputs = chat_app._chat_with_function_bridge(
                    client=client,
                    model="gpt-test",
                    input_items=[{"role": "user", "content": "Analyze the file"}],
                    max_tool_rounds=1,
                )

        self.assertIs(response, final_response)
        self.assertEqual(tool_text_outputs, [])
        self.assertEqual(create.call_count, 2)
        self.assertEqual(create.call_args_list[1].kwargs, {"model": "gpt-test", "input": unittest.mock.ANY})

    def test_max_tool_rounds_rejects_invalid_values(self) -> None:
        with patch.dict(chat_app.os.environ, {"OPENAI_MAX_TOOL_ROUNDS": "0"}, clear=False):
            with self.assertRaises(RuntimeError):
                chat_app._max_tool_rounds()
