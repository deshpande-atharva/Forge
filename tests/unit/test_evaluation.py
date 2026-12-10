"""Tests for the evaluation harness — executor, metrics, and baselines."""

from __future__ import annotations

from ml.datasets.generator import generate_dataset
from ml.datasets.models import ExampleCategory, ToolCall, TrainingExample
from ml.datasets.splitter import split_by_template
from ml.evaluation.baselines import first_tool_predict, random_predict, rule_based_predict
from ml.evaluation.executor import execute_sequence
from ml.evaluation.metrics import EvalResult, bootstrap_ci, compute_metrics, evaluate_example
from services.sandbox.mcp_tools import incident_v1_tools

# ── Executor ────────────────────────────────────────────────


class TestExecutor:
    def test_execute_single_call(self) -> None:
        call = ToolCall(tool_name="get_ticket", arguments={"ticket_id": "TKT-0001"})
        results, diffs = execute_sequence("incident_v1", [call])
        assert len(results) == 1
        assert results[0].success
        assert results[0].result["id"] == "TKT-0001"

    def test_execute_create_ticket(self) -> None:
        call = ToolCall(
            tool_name="create_ticket",
            arguments={"title": "Test ticket", "severity": "sev2"},
        )
        results, diffs = execute_sequence("incident_v1", [call])
        assert results[0].success
        assert results[0].result["title"] == "Test ticket"
        assert len(diffs) > 0

    def test_execute_sequence(self) -> None:
        calls = [
            ToolCall(tool_name="resolve_ticket", arguments={"ticket_id": "TKT-0001"}),
            ToolCall(tool_name="close_ticket", arguments={"ticket_id": "TKT-0001"}),
        ]
        results, diffs = execute_sequence("incident_v1", calls)
        assert len(results) == 2
        assert all(r.success for r in results)

    def test_execute_commerce(self) -> None:
        call = ToolCall(tool_name="get_product", arguments={"product_id": "PRD-0001"})
        results, diffs = execute_sequence("commerce", [call])
        assert results[0].success
        assert results[0].result["name"] == "Wireless Keyboard"

    def test_execute_v2(self) -> None:
        call = ToolCall(
            tool_name="create_incident",
            arguments={"title": "Test", "priority": "P2", "team": "platform"},
        )
        results, diffs = execute_sequence("incident_v2", [call])
        assert results[0].success

    def test_unknown_tool(self) -> None:
        call = ToolCall(tool_name="nonexistent", arguments={})
        results, diffs = execute_sequence("incident_v1", [call])
        assert not results[0].success
        assert "Unknown tool" in (results[0].error or "")

    def test_fresh_state_per_sequence(self) -> None:
        """Each execute_sequence starts with fresh fixture state."""
        # Create a ticket in one sequence
        call1 = ToolCall(
            tool_name="create_ticket",
            arguments={"title": "Temp", "severity": "sev3"},
        )
        execute_sequence("incident_v1", [call1])
        # Second sequence should have only fixture tickets
        call2 = ToolCall(tool_name="list_tickets", arguments={})
        results2, _ = execute_sequence("incident_v1", [call2])
        assert len(results2[0].result) == 3  # only fixtures


# ── Metrics ─────────────────────────────────────────────────


class TestMetrics:
    def test_bootstrap_ci(self) -> None:
        values = [1.0, 1.0, 0.0, 1.0, 0.0]
        mean, lower, upper = bootstrap_ci(values)
        assert mean == 0.6
        assert lower <= mean <= upper
        assert lower >= 0.0
        assert upper <= 1.0

    def test_bootstrap_empty(self) -> None:
        mean, lower, upper = bootstrap_ci([])
        assert mean == 0.0

    def test_bootstrap_single(self) -> None:
        mean, lower, upper = bootstrap_ci([0.5])
        assert mean == 0.5

    def test_evaluate_correct_tool_call(self) -> None:
        example = TrainingExample(
            id="test-1",
            category=ExampleCategory.SINGLE_TOOL,
            domain="incident_v1",
            user_request="Get ticket TKT-0001",
            tool_catalog=incident_v1_tools(),
            expected_calls=[ToolCall(tool_name="get_ticket", arguments={"ticket_id": "TKT-0001"})],
        )
        predicted = [ToolCall(tool_name="get_ticket", arguments={"ticket_id": "TKT-0001"})]
        result = evaluate_example(example, predicted)
        assert result.schema_valid == 1.0
        assert result.tool_selection_correct == 1.0
        assert result.argument_exact_match == 1.0
        assert result.task_success == 1.0
        assert result.hallucinated_call == 0.0

    def test_evaluate_wrong_tool(self) -> None:
        example = TrainingExample(
            id="test-2",
            category=ExampleCategory.SINGLE_TOOL,
            domain="incident_v1",
            user_request="Resolve ticket TKT-0001",
            tool_catalog=incident_v1_tools(),
            expected_calls=[
                ToolCall(tool_name="resolve_ticket", arguments={"ticket_id": "TKT-0001"})
            ],
        )
        predicted = [ToolCall(tool_name="close_ticket", arguments={"ticket_id": "TKT-0001"})]
        result = evaluate_example(example, predicted)
        assert result.tool_selection_correct == 0.0

    def test_evaluate_refusal(self) -> None:
        example = TrainingExample(
            id="test-3",
            category=ExampleCategory.UNAVAILABLE_TOOL,
            domain="incident_v1",
            user_request="Delete ticket TKT-0001",
            tool_catalog=incident_v1_tools(),
            expected_calls=[],
            expected_response_type="refusal",
        )
        result = evaluate_example(example, [], "refusal")
        assert result.task_success == 1.0
        assert result.clarification_correct == 1.0

    def test_empty_output_when_call_expected_is_invalid(self) -> None:
        """Producing no calls when a tool call is expected = schema_valid=0."""
        example = TrainingExample(
            id="test-empty",
            category=ExampleCategory.SINGLE_TOOL,
            domain="incident_v1",
            user_request="Get ticket TKT-0001",
            tool_catalog=incident_v1_tools(),
            expected_calls=[ToolCall(tool_name="get_ticket", arguments={"ticket_id": "TKT-0001"})],
        )
        # Model produces nothing
        result = evaluate_example(example, [], "tool_call")
        assert result.schema_valid == 0.0
        assert result.tool_selection_correct == 0.0
        assert result.task_success == 0.0

    def test_prose_only_output_is_invalid(self) -> None:
        """Model outputs prose with no tool calls = schema_valid=0."""
        example = TrainingExample(
            id="test-prose",
            category=ExampleCategory.SINGLE_TOOL,
            domain="incident_v1",
            user_request="Resolve ticket TKT-0001",
            tool_catalog=incident_v1_tools(),
            expected_calls=[
                ToolCall(tool_name="resolve_ticket", arguments={"ticket_id": "TKT-0001"})
            ],
        )
        result = evaluate_example(
            example, [], "tool_call", raw_model_output="I would resolve the ticket"
        )
        assert result.schema_valid == 0.0

    def test_unknown_tool_is_invalid(self) -> None:
        """Call to a tool not in catalog = schema_valid=0, hallucinated=1."""
        example = TrainingExample(
            id="test-unknown",
            category=ExampleCategory.SINGLE_TOOL,
            domain="incident_v1",
            user_request="Get ticket TKT-0001",
            tool_catalog=incident_v1_tools(),
            expected_calls=[ToolCall(tool_name="get_ticket", arguments={"ticket_id": "TKT-0001"})],
        )
        result = evaluate_example(
            example,
            [ToolCall(tool_name="nonexistent_tool", arguments={})],
            "tool_call",
        )
        assert result.schema_valid == 0.0
        assert result.hallucinated_call == 1.0

    def test_valid_call_is_valid(self) -> None:
        """Correct tool from catalog = schema_valid=1."""
        example = TrainingExample(
            id="test-valid",
            category=ExampleCategory.SINGLE_TOOL,
            domain="incident_v1",
            user_request="Get ticket TKT-0001",
            tool_catalog=incident_v1_tools(),
            expected_calls=[ToolCall(tool_name="get_ticket", arguments={"ticket_id": "TKT-0001"})],
        )
        result = evaluate_example(
            example,
            [ToolCall(tool_name="get_ticket", arguments={"ticket_id": "TKT-0001"})],
            "tool_call",
        )
        assert result.schema_valid == 1.0
        assert result.hallucinated_call == 0.0
        assert result.tool_selection_correct == 1.0

    def test_malformed_json_produces_empty_calls(self) -> None:
        """When parser can't extract calls, evaluate_example gets empty list."""
        example = TrainingExample(
            id="test-malformed",
            category=ExampleCategory.SINGLE_TOOL,
            domain="incident_v1",
            user_request="Get ticket TKT-0001",
            tool_catalog=incident_v1_tools(),
            expected_calls=[ToolCall(tool_name="get_ticket", arguments={"ticket_id": "TKT-0001"})],
        )
        # Simulate parser returning empty (malformed JSON couldn't be parsed)
        result = evaluate_example(example, [], "tool_call", raw_model_output='{"tool": broken}')
        assert result.schema_valid == 0.0
        assert result.task_success == 0.0

    def test_wrong_args_right_tool_is_not_success(self) -> None:
        """Calling the right tool with wrong arguments must NOT be task_success=1."""
        example = TrainingExample(
            id="test-wrong-args",
            category=ExampleCategory.SINGLE_TOOL,
            domain="incident_v1",
            user_request="Create a sev1 ticket titled 'Database outage'",
            tool_catalog=incident_v1_tools(),
            expected_calls=[
                ToolCall(
                    tool_name="create_ticket",
                    arguments={"title": "Database outage", "severity": "sev1"},
                )
            ],
        )
        # Model calls the right tool but with placeholder args
        result = evaluate_example(
            example,
            [
                ToolCall(
                    tool_name="create_ticket",
                    arguments={"title": "Incident Title", "severity": "sev1"},
                )
            ],
            "tool_call",
        )
        assert result.tool_selection_correct == 1.0
        assert result.argument_exact_match == 0.0
        assert result.task_success == 0.0, "Wrong args must not score task_success=1"

    def test_compute_metrics_aggregate(self) -> None:
        results = [
            EvalResult(
                example_id="1",
                category="single_tool",
                domain="incident_v1",
                schema_valid=1.0,
                tool_selection_correct=1.0,
                task_success=1.0,
            ),
            EvalResult(
                example_id="2",
                category="single_tool",
                domain="incident_v1",
                schema_valid=1.0,
                tool_selection_correct=0.0,
                task_success=0.0,
            ),
        ]
        metrics = compute_metrics(results)
        assert len(metrics) > 0
        schema_m = next(m for m in metrics if m.name == "schema_validity")
        assert schema_m.value == 1.0
        task_m = next(m for m in metrics if m.name == "task_success")
        assert task_m.value == 0.5


# ── Baselines ──────────────────────────────────────────────


class TestBaselines:
    def setup_method(self) -> None:
        self.dataset = generate_dataset(seed=42)
        _, self.eval_set = split_by_template(self.dataset)

    def test_rule_based_returns_calls(self) -> None:
        # Find a single_tool example
        ex = next(e for e in self.eval_set if e.category == ExampleCategory.SINGLE_TOOL)
        calls, resp_type = rule_based_predict(ex)
        assert isinstance(calls, list)

    def test_random_returns_calls(self) -> None:
        ex = self.eval_set[0]
        calls, resp_type = random_predict(ex)
        assert len(calls) == 1

    def test_first_tool_returns_calls(self) -> None:
        ex = self.eval_set[0]
        calls, resp_type = first_tool_predict(ex)
        assert len(calls) == 1
        assert calls[0].tool_name == ex.tool_catalog[0]["name"]

    def test_rule_based_on_refusal(self) -> None:
        """Rule-based baseline should produce valid output on adversarial examples.

        Note: a simple keyword baseline may not correctly refuse adversarial
        requests — that's expected and is what we're measuring.
        """
        ex = next(
            (e for e in self.eval_set if e.category == ExampleCategory.ADVERSARIAL),
            None,
        )
        if ex:
            calls, resp_type = rule_based_predict(ex)
            assert resp_type in ("refusal", "clarification", "tool_call")

    def test_baselines_produce_eval_results(self) -> None:
        """All baselines produce valid EvalResults for all eval examples."""
        for ex in self.eval_set[:5]:  # test first 5 for speed
            for predict_fn in [rule_based_predict, random_predict, first_tool_predict]:
                calls, resp_type = predict_fn(ex)
                result = evaluate_example(ex, calls, resp_type)
                assert isinstance(result, EvalResult)
                assert result.example_id == ex.id
