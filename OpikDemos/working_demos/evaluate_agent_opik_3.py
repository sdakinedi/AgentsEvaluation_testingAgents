import warnings
warnings.filterwarnings('ignore')

import os
from tqdm import tqdm
from opik import Opik
from opik.integrations.openai import track_openai
from opik.evaluation import evaluate
from opik.evaluation.metrics import base_metric, score_result
from tools import *  # your tool definitions
from main import start_main_span
from openai import AzureOpenAI

# 1. Setup Opik and LLM tracing
PROJECT_NAME = "software-testing-agent"
os.environ["OPIK_API_KEY"] = "ORCUCsiPVrZuGcj3WRrk9NeAF"

opik_client = Opik(project_name=PROJECT_NAME)
api_key = os.getenv("DIAL_API_KEY")
client = AzureOpenAI(
    api_key=api_key,
    api_version="2024-02-01",
    azure_endpoint="https://ai-proxy.lab.epam.com"
)
tracked_client = track_openai(client, project_name=PROJECT_NAME)
llm = tracked_client

# 2. Create evaluation dataset
dataset = opik_client.get_or_create_dataset(name="Tool-Calling Eval Dataset")
feature = "Ride booking"
requirements = "Include the following details for each test case: TC_ID, Requirement ID, TC_Description, Precondition, Steps, Expected Result."
context = "Uber App. Uber is a ride booking application"
framework = "Selenium"
language = "Python"
test_case = f"Verify the user is able to book a ride successfully on {context}"
additional_requirements = f"The code should be runnable in a {language} environment with Selenium installed."
agent_questions = [
    {
        "input": f"Can you write exactly 10 test cases for {feature}? Requirements: {requirements}. Context: {context}.",
        "expected_output": "generate_test_cases"
    },
]
dataset.insert(agent_questions)


# 3. Evaluation logic with integration of feedback score logging
def evaluation_task(dataset_item):
    user_msg = dataset_item["input"]
    expected_tool = dataset_item["expected_output"]
    
    # Capture agent output
    result = start_main_span([{"role": "user", "content": user_msg}])
    print("Agent Response:", result)
    
    traces = opik_client.search_traces(
        project_name=PROJECT_NAME,
        max_results=1000,
    )

    trace_dicts = [t for t in traces]  # Already dict-like
    print(f"Retrieved {len(trace_dicts)} traces")
    
    # Extract tool calls from traces
    tool_calls = []
    for trace in trace_dicts:
        events = trace.get("events", [])
        for event in events:
            if event.get("role") == "tool":
                tool_calls.append({
                    "function_name": event.get("tool_name", "unknown"),
                    "function_parameters": event.get("arguments", {})
                })
            elif "tool_calls" in event:
                for tc in event["tool_calls"]:
                    tool_calls.append({
                        "function_name": tc["function"]["name"],
                        "function_parameters": tc["function"].get("arguments", {})
                    })
    print("Tool Calls Identified:", tool_calls)
    
    # Optionally log feedback score on the last trace
    if trace_dicts:
        last_trace_id = trace_dicts[-1].get("trace_id")
        if last_trace_id:
            opik_client.log_feedback(
                trace_id=last_trace_id,
                feedback_scores=[{
                    "name": "tool_call_accuracy",
                    "value": 1.0 if tool_calls and tool_calls[0]["function_name"] == expected_tool else 0.0,
                    "reason": f"Expected {expected_tool}"
                }]
            )

    tool_call_repr = tool_calls[0]["function_name"] if tool_calls else ""
    return {"output": tool_call_repr}


# 4. Custom Metric: Tool Calling Capability
class ToolCallingCapability(base_metric.BaseMetric):
    def __init__(self, name: str = "tool_calling_capability"):
        self.name = name

    def score(self, actual_tool_calls, expected_tool_name, **kwargs):
        try:
            if not actual_tool_calls:
                return score_result.ScoreResult(self.name, 0, "No tool was called")
            actual = actual_tool_calls
            expected = expected_tool_name
            if actual == expected:
                return score_result.ScoreResult(self.name, 1, f"Correct tool: {actual}")
            return score_result.ScoreResult(self.name, 0, f"Wrong tool. Expected {expected}, got {actual}")
        except Exception as e:
            return score_result.ScoreResult(self.name, 0, f"Error scoring: {e}")


metrics = [ToolCallingCapability()]

# 5. Run evaluation
evaluation = evaluate(
    dataset=dataset,
    task=evaluation_task,
    scoring_metrics=metrics,
    experiment_name=f"SoftwareTestingAgent_ToolCallingEval_{PROJECT_NAME}_29Aug2025",
    project_name=PROJECT_NAME
)
