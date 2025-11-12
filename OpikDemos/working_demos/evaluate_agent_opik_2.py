import warnings
warnings.filterwarnings('ignore')

import os
from tqdm import tqdm
import pandas as pd
from opik import Opik
from opik.integrations.openai import track_openai
from opik.evaluation import evaluate
from main import start_main_span
from opik.evaluation.metrics import base_metric, score_result
from tools import *  # your tool definitions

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

# Track OpenAI calls with Opik
tracked_client = track_openai(client, project_name=PROJECT_NAME)

llm = tracked_client

# 2. Create dataset of test questions
dataset = opik_client.get_or_create_dataset(name="Tool-Calling Eval Dataset")

# Example configurations
feature = "Ride booking"
requirements = "Include the following details for each test case: TC_ID, Requirement ID, TC_Description, Precondition, Steps, Expected Result."
context = "Uber App. Uber is a ride booking application"
framework = "Selenium"
language = "Python"
additional_requirements = f"The code should be runnable in a {language} environment with Selenium installed."
data_requirements = f"Generate test data to test the negative, edge cases as well."
data_format = "JSON"
test_case = f"Verify the user is able to book a ride successfully on {context}"

automation_code_user_query = f"Can you write automation code to test the {test_case} with the {framework} in the {language}?. Please follow the {additional_requirements}"
test_cases_user_query = f"Can you write exactly 10 test cases for {feature}? Requirements: {requirements}. Context: {context}. "
test_data_user_query = f"Create test data for {feature} scenario with the requirement {data_requirements}in {data_format} format."


agent_questions = [
    {
        "input": f"Can you write exactly 10 test cases for {feature}? Requirements: {requirements}. Context: {context}. ",
        "expected_output": "generate_test_cases"
    },
]

dataset.insert(agent_questions)



for question in tqdm(agent_questions, desc="Processing questions"):
    try:
        ret = start_main_span([{"role": "user", "content": question}])
    except Exception as e:
        print(f"Error processing question: {question}")
        print(e)
        continue

# 3. Define the evaluation task
def evaluation_task(dataset_item):
    # Run agent logic
    # Call your agent with the input
    user_message_content = dataset_item["input"]
    expected_tool = dataset_item["expected_output"]
    result = start_main_span([{"role": "user", "content": user_message_content}])

    print("############# Agent Result:", result)

    tool_calls = []

    # Retrieve the most recent trace to isolate tool call
    traces = opik_client.search_traces(
        project_name=PROJECT_NAME,
        max_results=100000,
        filter_string=f'output contains "tool_calls"'  # filter by part of the input

    )
    # Convert to dict
    traces = [trace.dict() for trace in traces]

    print("################## Traces:", len(traces))


    for msg in traces:
            if msg.get("role") == "tool":  # tool response
                tool_calls.append({
                    "function_name": msg.get("tool_call_id", "unknown"),  # fallback
                    "function_parameters": msg.get("arguments", {})
                })
            elif "tool_calls" in msg:  # assistant deciding to call tools
                for tc in msg["tool_calls"]:
                    tool_calls.append({
                        "function_name": tc["function"]["name"],
                        "function_parameters": tc.get("function", {}).get("arguments", {})
                    })

    # get the tools_calls
    #tool_calls = traces.get("tool_calls", [])
    print("################## Tool Calls:", tool_calls)

    trace = traces[-1]  # or use logic to pick matching trace
    tool_call_repr = trace.get("tool_calls", [{}])[0].get("function_name", "")
    return {"output": tool_call_repr}

# Define Custom Metric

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
        
metrics = [ToolCallingCapability()]

# 5. Run evaluation
evaluation = evaluate(
    dataset=dataset,
    task=evaluation_task,
    scoring_metrics=metrics,
    experiment_name=f"SoftwareTestingAgent_ToolCallingEval_29Aug",
    project_name=PROJECT_NAME
)
