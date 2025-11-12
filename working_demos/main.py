from openai import OpenAI
import pandas as pd
import json
import os
import subprocess
import uuid
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from IPython.display import Markdown


# Phoenix and OpenInference imports for tracing
import phoenix as px
from phoenix.otel import register
from openinference.instrumentation.openai import OpenAIInstrumentor
from openinference.semconv.trace import SpanAttributes
from opentelemetry.trace import Status, StatusCode
from openinference.instrumentation import TracerProvider
from langchain_openai.chat_models import AzureChatOpenAI
from openai import AzureOpenAI

from tools import *

PHOENIX_API_KEY = os.getenv("PHOENIX_API_KEY")
DIAL_API_KEY = os.getenv("DIAL_API_KEY")
PHOENIX_EVAL_PROJECT = os.getenv("PHOENIX_EVAL_PROJECT")

# Initialize the OpenAI client
#api_key = "d99c6d76e9b2438ea40741d7c1f7c357"
api_key = DIAL_API_KEY

print(" Phoenix api key:", PHOENIX_API_KEY)
print(" Dial api key:", DIAL_API_KEY)

client = AzureOpenAI(
  api_key = api_key, # Put your API key here
  api_version = "2024-02-01", #tool_choice value as required is enabled only for api versions 2024-06-01 and later'
  azure_endpoint = "https://ai-proxy.lab.epam.com"
)


MODEL="gpt-35-turbo"
MODEL1="gpt-4o"


# Phoenix API Key for tracing
os.environ["PHOENIX_CLIENT_HEADERS"] = f"api_key={PHOENIX_API_KEY}"
os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = "https://app.phoenix.arize.com"

# Configure the Phoenix tracer
PROJECT_NAME = PHOENIX_EVAL_PROJECT
tracer_provider = register(
    project_name=PROJECT_NAME,
    auto_instrument=True  # Auto-instrument based on installed dependencies
)

OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)
tracer = tracer_provider.get_tracer(__name__)


# Define tools/functions that can be called by the model
tools = [
    {
        "type": "function",
        "function": {
            "name": "generate_test_cases",
            "description": "Generate test cases for a given feature or component based on requirements",
            "parameters": {
                "type": "object",
                "properties": {
                    "feature": {"type": "string", "description": "The feature or component being tested"},
                    "requirements": {"type": "string", "description": "Requirements specification for the feature"},
                    "context": {"type": "string", "description": "Additional context about the system or component"}
                },
                "required": ["feature", "requirements"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_test_data",
            "description": "Create test data for specific test scenarios",
            "parameters": {
                "type": "object",
                "properties": {
                    "scenario": {"type": "string", "description": "Description of the test scenario"},
                    "data_requirements": {"type": "string", "description": "Requirements for the test data"},
                    "format": {"type": "string", "description": "Format of the test data (JSON, CSV, etc.)"}
                },
                "required": ["scenario", "data_requirements"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_test_automation",
            "description": "Write automated test code based on test case description",
            "parameters": {
                "type": "object",
                "properties": {
                    "test_case": {"type": "string", "description": "Description of the test case"},
                    "framework": {"type": "string", "description": "Test framework to use (pytest, unittest, etc.)"},
                    "language": {"type": "string", "description": "Programming language for the test code"},
                    "requirements": {"type": "string", "description": "Additional requirements for the test code"}
                },
                "required": ["test_case"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "execute_tests",
            "description": "Execute tests using pytest",
            "parameters": {
                "type": "object",
                "properties": {
                    "test_file": {"type": "string", "description": "Specific test file to execute"},
                    "test_dir": {"type": "string", "description": "Directory containing tests to execute"},
                    "additional_args": {"type": "string", "description": "Additional arguments for pytest"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_test_results",
            "description": "Analyze test results and provide insights",
            "parameters": {
                "type": "object",
                "properties": {
                    "test_results": {"type": "string", "description": "Test execution results to analyze"}
                },
                "required": ["test_results"]
            }
        }
    }
]

# Dictionary mapping function names to their implementations
tool_implementations = {
    "generate_test_cases": generate_test_cases,
    "create_test_data": create_test_data,
    "write_test_automation": write_test_automation,
    "execute_tests": execute_tests,
    "analyze_test_results": analyze_test_results
}

# Code for executing the tools returned in the model's response
@tracer.chain()
def handle_tool_calls(tool_calls, messages):
    """Handle tool calls from the model"""
    for tool_call in tool_calls:
        function = tool_implementations[tool_call.function.name]
        function_args = json.loads(tool_call.function.arguments)
        result = function(**function_args)
        messages.append({"role": "tool", "content": result, "tool_call_id": tool_call.id})
    
    return messages

# System prompt for the agent
SYSTEM_PROMPT = """
    You are a software testing agent that follows the ReAct (Reasoning and Acting) paradigm. 
        You approach problems by going through cycles of:
        1. Thought: Think step-by-step about what needs to be done
        2. Action: Call a specific tool to take action
        3. Observation: Review the result of the action
        4. Repeat until the task is complete

        Always format your reasoning and actions as follows:
        Thought: <your reasoning>
        Action: <tool_name>
        Action Input: <tool parameters as JSON>

        After receiving an observation, continue with:
        Observation: <result from tool>
        Thought: <your reasoning>
        ... and so on until you reach a final answer.

        Final Answer: <complete response to the user>

        Available tools:
        - generate_test_case: Generate test cases for a specific feature
        - create_test_data: Generate test data for testing scenarios
        - write_test_automation: Write automation code for test execution
        - execute_tests: Execute the automation code
        - analyze_test_results: Analyze test results

    Use the available tools to assist with testing tasks. Always explain your testing approach and rationale.
"""

def run_agent(messages):
    """Run the agent with the provided messages"""
    print("Running agent with messages:", messages)
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    
    # Add system message if not present
    if not any(isinstance(message, dict) and message.get("role") == "system" for message in messages):
        system_message = {"role": "system", "content": SYSTEM_PROMPT}
        messages = [system_message] + messages

    while True:
        # Router Span
        print("Starting router call span")
        with tracer.start_as_current_span("router_call", openinference_span_kind="chain") as span:
            span.set_input(value=messages)
            response = client.chat.completions.create(
                model=MODEL1,
                messages=messages,
                tools=tools,
                tool_choice="auto"
            )
            
            messages.append(response.choices[0].message.model_dump())
            tool_calls = response.choices[0].message.tool_calls
            print("Received response with tool calls:", bool(tool_calls))
            span.set_status(StatusCode.OK)
    
            if tool_calls:
                print("Starting tool calls span")
                messages = handle_tool_calls(tool_calls, messages)
                span.set_output(value=tool_calls)
            else:
                print("No tool calls, returning final response")
                span.set_output(value=response.choices[0].message.content)
                return messages

def start_main_span(messages):
    """Start the main agent span and run the agent"""
    print("Starting main span with messages:", messages)
    
    with tracer.start_as_current_span("AgentRun", openinference_span_kind="agent") as span:
        span.set_input(value=messages)
        ret = run_agent(messages)
        print("Main span completed with return value")
        span.set_output(value=ret)
        span.set_status(StatusCode.OK)
        return ret




feature = f"Ride booking"
requirements = f"Include the following details for each test case: TC_ID, Requirement ID, TC_Description, Precondition, Steps, Expected Result."
context = f"Uber App. Uber is a ride booking application"
framework = "Selenium"
language = "Python"
additional_requirements  = "The code should be runnable in a python environment with Selenium installed."
test_data_requirements = f"Create a dataset with at least 15 different location pairs including urban, suburban, rural and international coordinates."
test_data_format = f"JSON dataset with at least 15 different location pairs including urban, suburban, rural and international coordinates"


automation_code_user_query = f"Can you write automation code to test the {feature} with the {framework} in the {language}?. Please follow the {additional_requirements}"
test_cases_user_query = f"Can you write test cases  for {feature}? Requirements: {requirements}. Context: {context}."
test_data_user_query = f"Create test data for different user locations for {feature} with {test_data_requirements} and {test_data_format}."

# Example usage
if __name__ == "__main__":
    result = start_main_span([
        {
            "role": "user",
            "content": test_cases_user_query
        }
    ])
    
    # Print the conversation
    for message in result:
        if message["role"] == "user":
            print(f"\nUSER: {message['content']}")
        elif message["role"] == "assistant":
            print(f"\nASSISTANT: {message['content']}")
        elif message["role"] == "tool":
            print(f"\nTOOL OUTPUT: {message['content'][:100]}...")