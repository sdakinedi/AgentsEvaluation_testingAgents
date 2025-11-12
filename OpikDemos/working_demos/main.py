from openai import OpenAI
import pandas as pd
import json
import os
import subprocess
import uuid
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

# Opik imports for tracing
from opik import track, Opik
from opik.integrations.openai import track_openai
from openai import AzureOpenAI

from tools import *

# Initialize Opik client
# Make sure to set your Opik API key in environment variable
os.environ["OPIK_API_KEY"] = "ORCUCsiPVrZuGcj3WRrk9NeAF"
opik_client = Opik(project_name="software-testing-agent")

# Initialize the OpenAI client
api_key = os.getenv("DIAL_API_KEY")

client = AzureOpenAI(
    api_key=api_key,
    api_version="2024-02-01",
    azure_endpoint="https://ai-proxy.lab.epam.com"
)

# Track OpenAI calls with Opik
tracked_client = track_openai(client, project_name="software-testing-agent")

MODEL = "gpt-3.5-turbo"
MODEL1 = "gpt-4o"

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
@track(project_name="software-testing-agent", name="handle_tool_calls")
def handle_tool_calls(tool_calls, messages):
    """Handle tool calls from the model"""
    tool_call_details = []
    
    for tool_call in tool_calls:
        function_name = tool_call.function.name
        function_args = json.loads(tool_call.function.arguments)
        
        # Log tool call details
        tool_call_details.append({
            "function_name": function_name,
            "arguments": function_args,
            "tool_call_id": tool_call.id
        })
        
        function = tool_implementations[function_name]
        result = function(**function_args)
        messages.append({"role": "tool", "content": result, "tool_call_id": tool_call.id})
    
    return messages

# System prompt for the agent
SYSTEM_PROMPT = """
You are a Software Testing Expert that helps with test planning, test case generation, test data creation, 
automated test implementation, and test result analysis.

Your capabilities include:
1. Generating comprehensive test cases based on requirements
2. Creating realistic test data for various scenarios
3. Writing test automation code in Python using frameworks like pytest
4. Executing tests and providing results
5. Analyzing test results to identify patterns and provide recommendations

When a user asks for help with testing, guide them through the process by asking about:
- The feature or application they want to test
- Specific requirements or user stories
- Their preferred testing framework
- Any specific testing concerns they have

Always use the available tools to assist with testing tasks. Always explain your testing approach and rationale.
"""

@track(project_name="software-testing-agent", name="run_agent")
def run_agent(messages):
    """Run the agent with the provided messages"""
    print("Running agent with messages:", messages)
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    
    # Add system message if not present
    if not any(isinstance(message, dict) and message.get("role") == "system" for message in messages):
        system_message = {"role": "system", "content": SYSTEM_PROMPT}
        messages = [system_message] + messages

    iteration_count = 1
    max_iterations = 1  # Prevent infinite loops

    while iteration_count <= max_iterations:
        iteration_count += 1
        print(f"Agent iteration {iteration_count}")
        
        # Make API call with Opik tracking
        response = tracked_client.chat.completions.create(
            model=MODEL1,
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )
        
        messages.append(response.choices[0].message.model_dump())
        tool_calls = response.choices[0].message.tool_calls
        print("Received response with tool calls:", bool(tool_calls))

        if tool_calls:
            print("Processing tool calls")
            messages = handle_tool_calls(tool_calls, messages)
        else:
            print("No tool calls, returning final response")
            return messages
    
    return messages

@track(project_name="software-testing-agent", name="start_main_span")
def start_main_span(messages):
    """Start the main agent span and run the agent"""
    print("Starting main agent span with messages:", messages)
    
    # Extract user query for logging
    user_query = ""
    if isinstance(messages, list) and len(messages) > 0:
        user_query = messages[0].get("content", "") if isinstance(messages[0], dict) else str(messages[0])
    elif isinstance(messages, str):
        user_query = messages
    
    # Run the agent
    result = run_agent(messages)
    
    print("Main agent span completed with return value")
    return result


# Example configurations
feature = "Ride booking"
requirements = "Include the following details for each test case: TC_ID, Requirement ID, TC_Description, Precondition, Steps, Expected Result."
context = "Uber App. Uber is a ride booking application"
framework = "Selenium"
language = "Python"
additional_requirements = f"The code should be runnable in a {language} environment with Selenium installed."
data_requirements = f"Generate test data to test the negative, edge cases as well."
data_format = "JSON"
automation_code_user_query = f"Can you write automation code to test the {feature} with the {framework} in the {language}?. Please follow the {additional_requirements}"
test_cases_user_query = f"Can you write exactly 10 test cases for {feature}? Requirements: {requirements}. Context: {context}. "
test_data_user_query = f"Create test data for {feature} scenario with the requirement {data_requirements}in {data_format} format."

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
            print(f"\nTOOL OUTPUT: {message['content'][:1000]}...")