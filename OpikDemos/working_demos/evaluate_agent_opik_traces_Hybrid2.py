import os
from opik import Opik
from opik.evaluation import evaluate
from opik.evaluation.metrics import base_metric, score_result
from datetime import datetime

# ----------------------------
# Setup Opik client
# ----------------------------
project_name = "software-testing-agent"
os.environ["OPIK_API_KEY"] = "ORCUCsiPVrZuGcj3WRrk9NeAF"

opik_client = Opik(project_name=project_name)

# ----------------------------
# Custom Metric Definition (same as before)
# ----------------------------
class ToolCallingCapability(base_metric.BaseMetric):
    def __init__(self, name: str = "tool_calling_capability"):
        self.name = name

    def score(self, tool_calls, expected_tool_calls, **kwargs):
        try:
            if not tool_calls:
                return score_result.ScoreResult(
                    name=self.name,
                    value=0,
                    reason="No tool was called"
                )

            actual_tool = tool_calls[0]["function_name"]
            expected_tool = expected_tool_calls[0]["function_name"]

            if actual_tool == expected_tool:
                return score_result.ScoreResult(
                    name=self.name,
                    value=1,
                    reason=f"Correct tool selected: {actual_tool}"
                )
            else:
                return score_result.ScoreResult(
                    name=self.name,
                    value=0,
                    reason=f"Wrong tool. Expected {expected_tool}, got {actual_tool}"
                )

        except Exception as e:
            return score_result.ScoreResult(
                name=self.name,
                value=0,
                reason=f"Scoring error: {e}"
            )

# ----------------------------
# Trace Evaluation Task
# ----------------------------
def evaluation_task_from_trace(trace):
    try:
        # Pull user input (first user message in trace)
        user_message = trace.get("input", "")

        # Extract actual tool calls from trace messages
        tool_calls = []
        for msg in trace.get("messages", []):
            if msg.get("role") == "tool":  # tool response
                tool_calls.append({
                    "function_name": msg.get("tool_call_id", "unknown"),
                    "function_parameters": msg.get("arguments", {})
                })
            elif "tool_calls" in msg:  # assistant planning to call tools
                for tc in msg["tool_calls"]:
                    tool_calls.append({
                        "function_name": tc["function"]["name"],
                        "function_parameters": tc.get("function", {}).get("arguments", {})
                    })

        # 🔑 Here you need a mapping: how do you know what tool was expected?
        # For now, assume we stored it in trace metadata ("expected_tool")
        expected_tool = trace.get("metadata", {}).get("expected_tool", "unknown")

        return {
            "input": user_message,
            "output": trace.get("messages", []),
            "tool_calls": tool_calls,
            "expected_tool_calls": [{"function_name": expected_tool, "function_parameters": {}}]
        }

    except Exception as e:
        return {
            "input": trace.get("input", ""),
            "output": "Error processing trace.",
            "tool_calls": [],
            "expected_tool_calls": [{"function_name": "unknown", "function_parameters": {}}],
            "error": str(e)
        }

# ----------------------------
# Fetch Traces & Run Evaluation
# ----------------------------
now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
experiment_name = f"SoftwareTestingAgent_TraceEval_{now}"

# Example: fetch last 10 traces (adjust as needed)
#traces = opik_client.get_traces(limit=10)


# Convert traces into dataset-like items
trace_items = [evaluation_task_from_trace(t) for t in traces]

# Run evaluation
metrics = [ToolCallingCapability()]

eval_results = evaluate(
    experiment_name=experiment_name,
    dataset=trace_items,       
    task=lambda x: x,           
    scoring_metrics=metrics
)

print("Trace Evaluation Completed. Results logged to Opik.")
