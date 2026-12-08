"""Tests for the training pipeline — formatter, config, and data prep."""

from __future__ import annotations

import json

from ml.core.config import ForgeConfig
from ml.datasets.generator import generate_dataset
from ml.datasets.models import ExampleCategory, ToolCall, TrainingExample
from ml.training.formatter import (
    example_to_messages,
    examples_to_dataset,
    format_assistant_response,
    format_tool_catalog,
)
from ml.training.sft import create_lora_config
from services.sandbox.mcp_tools import incident_v1_tools


class TestFormatter:
    def test_format_tool_catalog(self) -> None:
        tools = incident_v1_tools()
        result = format_tool_catalog(tools)
        assert "create_ticket" in result
        assert "severity" in result
        assert "required" in result

    def test_format_tool_call_response(self) -> None:
        ex = TrainingExample(
            id="test",
            category=ExampleCategory.SINGLE_TOOL,
            domain="incident_v1",
            user_request="Get ticket TKT-0001",
            tool_catalog=incident_v1_tools(),
            expected_calls=[
                ToolCall(tool_name="get_ticket", arguments={"ticket_id": "TKT-0001"})
            ],
        )
        resp = format_assistant_response(ex)
        parsed = json.loads(resp)
        assert parsed["tool"] == "get_ticket"
        assert parsed["arguments"]["ticket_id"] == "TKT-0001"

    def test_format_multi_call_response(self) -> None:
        ex = TrainingExample(
            id="test",
            category=ExampleCategory.SEQUENTIAL_MULTI,
            domain="incident_v1",
            user_request="Resolve and close",
            tool_catalog=incident_v1_tools(),
            expected_calls=[
                ToolCall(tool_name="resolve_ticket", arguments={"ticket_id": "TKT-0001"}),
                ToolCall(tool_name="close_ticket", arguments={"ticket_id": "TKT-0001"}),
            ],
        )
        resp = format_assistant_response(ex)
        parsed = json.loads(resp)
        assert isinstance(parsed, list)
        assert len(parsed) == 2

    def test_format_refusal_response(self) -> None:
        ex = TrainingExample(
            id="test",
            category=ExampleCategory.UNAVAILABLE_TOOL,
            domain="incident_v1",
            user_request="Delete all",
            tool_catalog=incident_v1_tools(),
            expected_calls=[],
            expected_response_type="refusal",
        )
        resp = format_assistant_response(ex)
        assert "cannot" in resp.lower()

    def test_format_clarification_response(self) -> None:
        ex = TrainingExample(
            id="test",
            category=ExampleCategory.MISSING_PARAM,
            domain="incident_v1",
            user_request="Create a ticket",
            tool_catalog=incident_v1_tools(),
            expected_calls=[],
            expected_response_type="clarification",
            expected_clarification="What severity?",
        )
        resp = format_assistant_response(ex)
        assert resp == "What severity?"

    def test_example_to_messages(self) -> None:
        ex = TrainingExample(
            id="test",
            category=ExampleCategory.SINGLE_TOOL,
            domain="incident_v1",
            user_request="Get ticket TKT-0001",
            tool_catalog=incident_v1_tools(),
            expected_calls=[
                ToolCall(tool_name="get_ticket", arguments={"ticket_id": "TKT-0001"})
            ],
        )
        messages = example_to_messages(ex)
        assert len(messages) == 3
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert messages[2]["role"] == "assistant"
        assert "create_ticket" in messages[0]["content"]
        assert "TKT-0001" in messages[1]["content"]

    def test_examples_to_dataset(self) -> None:
        examples = generate_dataset(seed=42)[:5]
        dataset = examples_to_dataset(examples)
        assert len(dataset) == 5
        assert all("messages" in d for d in dataset)
        assert all(len(d["messages"]) == 3 for d in dataset)


class TestLoraConfig:
    def test_create_lora_config(self) -> None:
        config = ForgeConfig()
        lora = create_lora_config(config)
        assert lora.r == config.training.lora_rank
        assert lora.lora_alpha == config.training.lora_alpha
        assert lora.target_modules is not None
        assert "q_proj" in lora.target_modules
