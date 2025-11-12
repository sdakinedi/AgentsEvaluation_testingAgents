import os
from opik import Opik
from opik.evaluation import evaluate
from opik.evaluation.metrics import base_metric, score_result
from datetime import datetime

from main_agent import *  # import your agent entrypoint


# Setup Opik client
project_name = "TestingAgents_1"
os.environ["OPIK_API_KEY"] = "ORCUCsiPVrZuGcj3WRrk9NeAF"

opik_client = Opik(project_name=project_name)


# Create dataset
now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
dataset_name = f"agent-evaluation-questions-{now}"


dataset = opik_client.get_or_create_dataset(name=dataset_name)

print("########## Dataset loaded:", dataset.name)


# Example configurations
feature = "Ride booking"
scenario = "User books a ride successfully"
requirements = "Include the following details for each test case: TC_ID, Requirement ID, TC_Description, Precondition, Steps, Expected Result."
context = "Uber App. Uber is a ride booking application"
framework = "Selenium"
language = "Python"
additional_requirements = f"The code should be runnable in a {language} environment with Selenium installed."
data_requirements = f"""Generate test data to test the negative, edge cases as well. 
                    You can assume sample source and destination locations and sample dates in DD/MM/YYYY format.
                    do not ask for any additional information."""
data_format = "JSON"
test_case = f"Verify the user is able to book a ride successfully on {context}"

automation_code_user_query = f"Can you write automation code to test the {test_case} with the {framework} in the {language}?. Please follow the {additional_requirements}"
test_cases_user_query = f"Can you write exactly 10 test cases for {feature}? Requirements: {requirements}. Context: {context}. "
test_data_user_query = f"Create test data for {feature} scenario with the requirement {data_requirements}in {data_format} format."

########## 
###### STEP 1: Build Test Cases: your evaluation dataset with inputs and expected outputs
##########
items = [
     {
        "input": f"Can you write 5 test cases for {feature}? Requirements: {requirements}. Context: {context}. ",
        "expected_output": "generate_test_cases"
    },
     {
        "input": f"Create test data for scenario {scenario}  with the requirement {data_requirements} in {data_format} format.",
        "expected_output": "create_test_data"
    }
]

dataset.insert(items)  # Insert if not already in Opik dataset



# Define Custom Metric 
########## 
###### STEP 3: Create Evaluators or Evaluation Metrics
##########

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


########## 
###### STEP 2: Identify your traced agent steps for evaluation
##########

# Evaluation Task
def evaluation_task(dataset_item):
    try:
        user_message_content = dataset_item["input"]
        expected_tool = dataset_item["expected_output"]

        # Call your agent with the input
        result = start_main_span([{"role": "user", "content": user_message_content}])

        tool_calls = []

        # Extract actual tool calls from agent's messages
        for msg in result:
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

        

        return { 
            "input": user_message_content,
            "output": result,
            "tool_calls": tool_calls,
            "expected_tool_calls": [{"function_name": expected_tool, "function_parameters": {}}]
        }

    except Exception as e:
        return {
            "input": dataset_item.get("input", ""),
            "output": "Error processing input.",
            "tool_calls": [],
            "expected_tool_calls": [{"function_name": "unknown", "function_parameters": {}}],
            "error": str(e)
        }



########## 
###### STEP 4: Run Evaluation
##########
metrics = [ToolCallingCapability()]

eval_results = evaluate(
    experiment_name=f"TestingAgent_ToolCallingEval_{now}",
    dataset=dataset,
    task=evaluation_task,
    scoring_metrics=metrics,
    project_name=project_name
)

print("Evaluation Completed. Results logged to Opik.")