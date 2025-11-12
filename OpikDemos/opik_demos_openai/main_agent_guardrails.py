from openai import OpenAI
import openai
import pandas as pd
import json
import os
import subprocess
import uuid
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import time
import asyncio

# Opik imports for tracing
from opik import track, Opik
from opik.integrations.openai import track_openai
from openai import AzureOpenAI

# Guardrails imports
from guardrails import Guard
from guardrails.hub import ProfanityFree

from tools import *

# Initialize Opik client
# Make sure to set your Opik API key in environment variable
os.environ["OPIK_API_KEY"] = "ORCUCsiPVrZuGcj3WRrk9NeAF"
project_name = "TestingAgents_2"
opik_client = Opik(project_name=project_name)

# Initialize the Guard with validators
guard = Guard().use_many(
    ProfanityFree(on_fail="exception"),
    # Add more validators as needed:
    # ToxicLanguage(threshold=0.7, validation_method="sentence", on_fail="exception"),
    # PII validators, Hallucination validators, HateSpeech validators, etc.
)

MODEL1 = "gpt-3.5-turbo"

api_key = os.getenv("OPENAI_API_KEY")

# Initialize OpenAI client with timeout configuration
client = OpenAI(
    api_key=api_key,
    timeout=300,  # Set timeout to 300 seconds
    max_retries=3   # Add retry logic
)

print(f"API Key configured: {bool(api_key)}")

# Track OpenAI calls with Opik
tracked_client = track_openai(client, project_name=project_name)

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

# Guardrails input validation function
@track(project_name=project_name, name="validate_user_input")
async def evaluate_input(user_input: str):
    """Validate user input against safety checks using guardrails"""
    try:
        print(f"Validating user input: {user_input[:100]}...")  # Log first 100 chars for debugging
        
        # Run the guard on the user input
        result = guard.validate(user_input, return_validated_output=True)
        
        print(f"Validation result: passed={result.validation_passed}")
        
        return {
            "status": "safe",
            "validated_output": result.validated_output,
            "validation_passed": result.validation_passed
        }
    except Exception as e:
        print(f"Validation failed with error: {str(e)}")
        return {
            "status": "unsafe",
            "error": str(e),
            "validation_passed": False
        }

def extract_user_content(messages):
    """Extract user content from messages for validation"""
    user_content = ""
    
    if isinstance(messages, str):
        user_content = messages
    elif isinstance(messages, list):
        for message in messages:
            if isinstance(message, dict) and message.get("role") == "user":
                user_content += message.get("content", "") + " "
    
    return user_content.strip()

# Code for executing the tools returned in the model's response
@track(project_name=project_name, name="handle_tool_calls")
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
        
        print(f"Executing tool: {function_name}")
        
        # Add retry logic for tool execution
        max_retries = 2
        retry_delay = 2  # seconds
        
        for attempt in range(max_retries):
            try:
                function = tool_implementations[function_name]
                result = function(**function_args)
                messages.append({"role": "tool", "content": result, "tool_call_id": tool_call.id})
                break  # Success, exit retry loop
            except Exception as e:
                print(f"Tool execution attempt {attempt + 1} failed: {str(e)}")
                if attempt == max_retries - 1:  # Last attempt
                    error_result = f"Tool execution failed after {max_retries} attempts: {str(e)}"
                    messages.append({"role": "tool", "content": error_result, "tool_call_id": tool_call.id})
                else:
                    time.sleep(retry_delay)  # Wait before retrying
    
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

@track(project_name=project_name, name="run_agent")
def run_agent(messages):
    """Run the agent with the provided messages"""
    print("Running agent with messages:", len(messages), "messages")
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    
    # Add system message if not present
    if not any(isinstance(message, dict) and message.get("role") == "system" for message in messages):
        system_message = {"role": "system", "content": SYSTEM_PROMPT}
        messages = [system_message] + messages

    iteration_count = 1
    max_iterations = 2  # Increased iterations to handle retries

    while iteration_count < max_iterations:
        iteration_count += 1
        print(f"Agent iteration {iteration_count}")
        
        try:
            # Make API call with Opik tracking and retry logic
            response = tracked_client.chat.completions.create(
                model=MODEL1,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                timeout=300  # Explicit timeout
            )
            
            assistant_message = response.choices[0].message
            messages.append(assistant_message.model_dump())
            tool_calls = assistant_message.tool_calls
            print("Received response with tool calls:", bool(tool_calls))

            if tool_calls:
                print("Processing tool calls")
                messages = handle_tool_calls(tool_calls, messages)
                
                # Continue to next iteration to get final response
                continue
            else:
                print("No tool calls, returning final response")
                return messages
                
        except Exception as e:
            print(f"API call failed in iteration {iteration_count}: {str(e)}")
            if iteration_count == max_iterations:
                # Return error message on final failure
                error_message = {
                    "role": "assistant", 
                    "content": f"I encountered an error while processing your request: {str(e)}. Please try again or check your network connection."
                }
                messages.append(error_message)
                return messages
            else:
                # Wait before retrying
                print(f"Retrying in 3 seconds...")
                time.sleep(3)
    
    return messages

@track(project_name=project_name, name="start_main_span")
async def start_main_span(messages):
    """Start the main agent span with input validation and run the agent"""
    print("Starting main agent span with input validation")
    
    # Extract user content for validation
    user_content = extract_user_content(messages)
    
    if not user_content:
        print("No user content found to validate")
        return [{
            "role": "assistant",
            "content": "I didn't receive any user input to process. Please provide a question or request about software testing."
        }]
    
    # Validate user input using guardrails
    print("Validating user input with guardrails...")
    validation_result = await evaluate_input(user_content)
    
    # Handle validation results
    if validation_result["status"] == "unsafe" or not validation_result.get("validation_passed", False):
        print(f"Input validation failed: {validation_result.get('error', 'Unknown validation error')}")
        
        # Return graceful rejection message
        rejection_message = {
            "role": "assistant",
            "content": "I'm sorry, but I cannot process your request as it doesn't meet our safety guidelines. Please rephrase your question in a more appropriate way, and I'll be happy to help you with your software testing needs."
        }
        
        # Add rejection message to conversation
        if isinstance(messages, list):
            return messages + [rejection_message]
        else:
            return [{"role": "user", "content": str(messages)}, rejection_message]
    
    print("Input validation passed. Proceeding with agent execution...")
    
    # If validation passes, proceed with normal agent execution
    result = run_agent(messages)
    
    print("Main agent span completed successfully")
    return result

# Wrapper function to handle async execution
@track(project_name=project_name, name="start_agent_with_validation")
def start_agent_with_validation(messages):
    """Synchronous wrapper for the async start_main_span function"""
    return asyncio.run(start_main_span(messages))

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
test_cases_user_query = f"Can you write  5 test cases for {feature}? Requirements: {requirements}. Context: {context}. "
test_data_user_query = f"Create test data for {feature} scenario with the requirement {data_requirements}in {data_format} format."
test_date_user_query_insufficient = f"Create test data for {feature} scenario."

# query that should fail guardrails
unsafe_test_query = "This is some bullshit idea and I don't give a damn about it." 

# Usage of the agent with a user query
if __name__ == "__main__":
    # Use the new validation-enabled function
    result = start_agent_with_validation([
        {
            "role": "user",
            "content": test_cases_user_query  
        }
    ])

    print("\n\nFinal conversation with the agent:")
    print("====================================")
    print(f" result: {result}")
    print("====================================")
    
    # Print the conversation
    for message in result:
        if message["role"] == "user":
            print(f"\nUSER: {message['content']}")
        elif message["role"] == "assistant":
            print(f"\nASSISTANT: {message.get('content', 'No content')}")
        elif message["role"] == "tool":
            print(f"\nTOOL OUTPUT: {message['content'][:1000]}...")
            if len(message['content']) > 1000:
                print(f"... (truncated, total length: {len(message['content'])} characters)")

