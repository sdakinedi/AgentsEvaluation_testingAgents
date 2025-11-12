import warnings
warnings.filterwarnings('ignore')

import phoenix as px
from phoenix.evals import OpenAIModel, llm_classify, TOOL_CALLING_PROMPT_TEMPLATE
from phoenix.experiments import run_experiment, evaluate_experiment
from phoenix.experiments.types import Example
from phoenix.experiments.evaluators import create_evaluator
import pandas as pd
import json
from datetime import datetime

from main import *
from tools import *

import os
import nest_asyncio
nest_asyncio.apply()

PHOENIX_API_KEY = os.getenv("PHOENIX_API_KEY")
DIAL_API_KEY = os.getenv("DIAL_API_KEY")
PROJECT_NAME = os.getenv("PHOENIX_EVAL_PROJECT")

api_key = DIAL_API_KEY

# Define OpenAI Model for evaluation
eval_model = OpenAIModel(
    api_key=api_key,
    azure_endpoint="https://ai-proxy.lab.epam.com",
    api_version = "2024-02-01",
    azure_deployment="gpt-4o",
)

tracer_provider = register(
  project_name=PROJECT_NAME, 
  auto_instrument=True # Auto-instrument your app based on installed dependencies
)

# Define Dataset: 
feature = f"Ride booking"
requirements = f"Include the following details for each test case: TC_ID, Requirement ID, TC_Description, Precondition, Steps, Expected Result."
context = f"Uber App. Uber is a ride booking application"
framework = "Selenium"
language = "Python"
additional_requirements  = "The code should be runnable in a python environment with Selenium installed."

test_data_requirements = f"Create a dataset with at least 15 different location pairs including urban, suburban, rural and international coordinates."
test_data_format = f"JSON dataset with at least 15 different location pairs including urban, suburban, rural and international coordinates"
test_data_user_query = f"Create test data for different user locations for {feature} with {test_data_requirements} and {test_data_format}."


automation_code_user_query = f"Can you write automation code to test the {feature} with the {framework} in the {language}?. Please follow the {additional_requirements}"

test_cases_user_query = f"Can you write test cases  for {feature}? Requirements: {requirements}. Context: {context}."

overall_experiment_questions = [
    {'question': test_cases_user_query,
     'expected_result': 'Test case suite containing 10+ test scenarios covering basic flow, edge cases, and error conditions', 
     'tool_use': 'generate_test_case'},
    
    {'question': test_data_user_query,
     'expected_result': 'JSON dataset with at least 15 different location pairs including urban, suburban, rural and international coordinates', 
     'tool_use': 'generate_test_data'},

    {'question': automation_code_user_query, 
     'expected_result': 'Python Selenium automation script that tests the ride booking functionality with proper setup and teardown and that is compilale and runnable', 
     'tool_use': 'write_test_automation'},
    
    # {'question': "Can you write test cases for payment methods in ride booking? Requirements: Include the following details for each test case: TC_ID, Requirement ID, TC_Description, Precondition, Steps, Expected Result. Context: Uber App. Uber is a ride booking application.",
    #  'expected_result': 'Test case suite containing multiple payment method scenarios including credit card, PayPal, and cash options', 
    #  'tool_use': 'generate_test_cases'},
    
    # {'question': "Create test data for different fare types and surge pricing scenarios for ride booking with JSON format and at least 10 different time-location combinations.",
    #  'expected_result': 'JSON dataset with varied fare types, surge multipliers, times of day, and demand levels', 
    #  'tool_use': 'generate_test_data'},
    
    # {'question': "Can you write automation code to test the ride cancellation feature with Selenium in Python? The code should handle both driver and rider cancellation scenarios.",
    #  'expected_result': 'Python script using Selenium that tests ride cancellation flows with proper verification steps', 
    #  'tool_use': 'write_automation_code'},
    
    # {'question': "Execute the automated tests for the ride booking basic flow on Chrome browser",
    #  'expected_result': 'Test execution results showing pass/fail status of each step in the ride booking process', 
    #  'tool_use': 'exec_automation_code'},
    
    # {'question': "Analyze the results of our recent performance tests on the ride matching algorithm",
    #  'expected_result': 'Analysis showing patterns in matching speed, accuracy, and efficiency across different demand conditions', 
    #  'tool_use': 'analyze_results'},
    
    # {'question': "Can you write test cases for scheduling a future ride? Requirements: Include the following details for each test case: TC_ID, Requirement ID, TC_Description, Precondition, Steps, Expected Result. Context: Uber App. Uber is a ride booking application.",
    #  'expected_result': 'Test suite covering scheduling rides for different times, cancellation policies, and reminder notifications', 
    #  'tool_use': 'generate_test_cases'},
    
    # {'question': "Create test data for driver availability patterns in different neighborhoods and times for ride booking application testing",
    #  'expected_result': 'JSON dataset with driver counts, locations, and availability across different times and areas', 
    #  'tool_use': 'generate_test_data'},
    
    # {'question': "Can you write automation code to test the rider rating feature after completing a ride using Selenium in Python?",
    #  'expected_result': 'Python script that automates the process of completing a ride and testing the rating functionality', 
    #  'tool_use': 'write_automation_code'},
    
    # {'question': "Execute the cross-platform tests for ride booking on Android and iOS simulators",
    #  'expected_result': 'Execution results comparing functionality and UI consistency between platforms', 
    #  'tool_use': 'exec_automation_code'},
    
    # {'question': "Analyze the test results from our ride ETA prediction accuracy tests across different traffic conditions",
    #  'expected_result': 'Analysis comparing predicted vs. actual arrival times with insights on factors affecting accuracy', 
    #  'tool_use': 'analyze_results'},
    
    # {'question': "Can you write test cases for splitting fare with multiple riders? Requirements: Include the following details for each test case: TC_ID, Requirement ID, TC_Description, Precondition, Steps, Expected Result. Context: Uber App. Uber is a ride booking application.",
    #  'expected_result': 'Test suite covering fare splitting invitation, acceptance, rejection, and payment verification scenarios', 
    #  'tool_use': 'generate_test_cases'},
    
    # {'question': "Create test data for different rider profiles including regular users, premium users, and users with accessibility needs",
    #  'expected_result': 'JSON dataset with varied user profiles, preferences, ratings, and special requirements', 
    #  'tool_use': 'generate_test_data'},
    
    # {'question': "Can you write automation code to test the UberPool/shared ride matching functionality using Selenium in Python?",
    #  'expected_result': 'Python code that tests the rider matching, route optimization, and fare calculation for shared rides', 
    #  'tool_use': 'write_automation_code'},
    
    # {'question': "Execute the accessibility compliance tests for the ride booking flow for vision-impaired users",
    #  'expected_result': 'Test execution results showing WCAG compliance and screen reader compatibility', 
    #  'tool_use': 'exec_automation_code'},
    
    # {'question': "Analyze the results from our A/B testing of the new vs old ride request UI",
    #  'expected_result': 'Analysis comparing completion rates, time-to-book, and user errors between interface versions', 
    #  'tool_use': 'analyze_results'},
    
    # {'question': "Can you write test cases for adding and changing destination during an ongoing ride? Requirements: Include the following details for each test case: TC_ID, Requirement ID, TC_Description, Precondition, Steps, Expected Result. Context: Uber App. Uber is a ride booking application.",
    #  'expected_result': 'Test case suite covering mid-ride destination changes, multiple stops, and route recalculation', 
    #  'tool_use': 'generate_test_cases'},
    
    # {'question': "Create test data for different vehicle types and special requests for ride booking testing",
    #  'expected_result': 'JSON dataset with various vehicle options, availability, and special request combinations', 
    #  'tool_use': 'generate_test_data'},
    
    # {'question': "Can you write automation code to test the emergency contact feature during ride booking with Selenium in Python?",
    #  'expected_result': 'Python script that tests the emergency contact sharing functionality with verification steps', 
    #  'tool_use': 'write_automation_code'},
    
    # {'question': "Execute the stress tests for the ride booking system during peak hours simulation",
    #  'expected_result': 'Execution results showing system performance under high load conditions with concurrent bookings', 
    #  'tool_use': 'exec_automation_code'},
    
    # {'question': "Analyze the regression test results after the latest map integration update",
    #  'expected_result': 'Analysis identifying any functionality regressions in location accuracy or routing after the update', 
    #  'tool_use': 'analyze_results'},
    
    # {'question': "Can you write test cases for applying and validating promotion codes? Requirements: Include the following details for each test case: TC_ID, Requirement ID, TC_Description, Precondition, Steps, Expected Result. Context: Uber App. Uber is a ride booking application.",
    #  'expected_result': 'Test suite covering various promotion types, validation rules, and application scenarios', 
    #  'tool_use': 'generate_test_cases'},
    
    # {'question': "Create test data for ride history and receipts testing including various ride types, fares, and payment methods",
    #  'expected_result': 'JSON dataset with comprehensive ride history entries containing detailed trip and payment information', 
    #  'tool_use': 'generate_test_data'}
]

# Convert Questions to DataFrame
overall_experiment_df = pd.DataFrame(overall_experiment_questions)

# Capture the Current Time
now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# Upload Dataset for Experiment in Phoenix
dataset = px.Client().upload_dataset(
    dataframe=overall_experiment_df, 
    dataset_name=f"overall_experiment_inputs-{now}", 
    input_keys=["question"], 
    output_keys=["expected_result", "tool_use"]
)

# Evaluation Prompts for Clarity, Correctness
CLARITY_LLM_JUDGE_PROMPT = """
In this task, analyze the question and the generated answer. Evaluate the clarity of the answer in 
addressing the question. Respond with "clear" if the answer is precise and well-structured or "unclear" 
if it is vague, disorganized, or unrelated.

Query: {query}
Answer: {response}
Use step-by-step reasoning before giving the label.

EXPLANATION: Provide reasoning on clarity.
LABEL: "clear" or "unclear"
"""

ENTITY_CORRECTNESS_LLM_JUDGE_PROMPT = """
Determine whether the answer matches the query's context and entities accurately. Use "correct" if 
entities are properly referenced and match the intent; otherwise, use "incorrect".

Query: {query}
Answer: {response}
EXPLANATION: Provide reasoning for the correctness of entities.
LABEL: "correct" or "incorrect"
"""

# Evaluator for Tool-Calling Correctness
def evaluate_function_calls(input: dict, output: dict) -> float:
    """Evaluate the correctness of the function calls."""
    if output is None:
        return 0
    tool_calls = output.get("tool_calls", [])
    if not tool_calls:
        return 0  # No tool calls
    eval_df = pd.DataFrame({
        "question": [input.get("question")] * len(tool_calls),
        "tool_call": [tc for tc in tool_calls]
    })
    tool_call_eval = llm_classify(
        data=eval_df,
        template=TOOL_CALLING_PROMPT_TEMPLATE.template[0].template.replace(
            "{tool_definitions}", json.dumps(tools).replace("{", '"').replace("}", '"')
        ),
        model=eval_model,
        rails=["correct", "incorrect"],
        provide_explanation=True
    )
    return tool_call_eval['label'].apply(lambda label: 1 if label == "correct" else 0).mean()

# Clarity Evaluator
def evaluate_output_clarity(output: dict, input: dict) -> bool:
    """Determines whether the output is clear in answering the query."""
    assistant_messages = [
        msg for msg in output.get("unchanged_messages", [])
        if msg.get("role") == "assistant" and msg.get("content")
    ]
    if not assistant_messages:
        return False
    last_response = assistant_messages[-1]["content"]

    df = pd.DataFrame({
        "query": [input.get("question")],
        "response": [last_response]
    })
    clarity_eval = llm_classify(
        data=df,
        template=CLARITY_LLM_JUDGE_PROMPT,
        model=eval_model,
        rails=["clear", "unclear"],
        provide_explanation=True
    )
    return clarity_eval['label'].iloc[0] == "clear"

# Correctness Evaluator
def evaluate_entity_correctness(output: dict, input: dict) -> bool:
    """Checks the correctness of entities in the response."""
    assistant_messages = [
        msg for msg in output.get("unchanged_messages", [])
        if msg.get("role") == "assistant" and msg.get("content")
    ]
    if not assistant_messages:
        return False
    assistant_response = assistant_messages[-1]["content"]

    df = pd.DataFrame({
        "query": [input.get("question")],
        "response": [assistant_response]
    })
    entity_eval = llm_classify(
        data=df,
        template=ENTITY_CORRECTNESS_LLM_JUDGE_PROMPT,
        model=eval_model,
        rails=["correct", "incorrect"],
        provide_explanation=True
    )
    return entity_eval['label'].iloc[0] == "correct"

# Code Runnability Evaluator
def code_is_runnable(output: dict) -> bool:
    """Checks if the generated code (if any) runs successfully."""
    generated_code = output.get("tool_responses")
    if not generated_code:
        return False
    generated_code = next((r for r in generated_code if r.get("tool_name") == "write_test_automation"), None)
    if not generated_code:
        return False
    test_code = generated_code.get("tool_response", "")
    if "`" in test_code:
        test_code = test_code.replace("```python", "").replace("```", "")
    try:
        exec(test_code)  # Executes the code to ensure it runs
        return True
    except Exception as e:
        print(f"Code execution error: {str(e)}")
        return False

# Processing Messages Output from Agent
def process_messages(messages):
    tool_calls, tool_responses, final_output = [], [], None
    for message in messages:
        if message.get("tool_calls"):
            tool_calls.extend(message['tool_calls'])
        if message['role'] == "tool" and "tool_call_id" in message:
            tool_responses.append({
                "tool_name": message.get("tool_call_id"),
                "tool_response": message['content']
            })
        if message['role'] == "assistant" and "tool_calls" not in message:
            final_output = message['content']
    return {
        "tool_calls": tool_calls,
        "tool_responses": tool_responses,
        "final_output": final_output,
        "unchanged_messages": messages,
        "path_length": len(messages)
    }

# Running the experiment
def agent_task_runner(example: Example) -> dict:
    messages = [{"role": "user", "content": example.input.get("question")}]
    response = start_main_span(messages)
    return process_messages(response)

# Run Experiment
experiment = run_experiment(
    dataset=dataset,
    task=agent_task_runner,
    evaluators=[
        evaluate_function_calls,
        evaluate_output_clarity,
        evaluate_entity_correctness,
        code_is_runnable
    ],
    experiment_name="Overall Software Testing Agent Evaluation",
    experiment_description="Evaluating the Agent's ability to handle software testing queries."
)
