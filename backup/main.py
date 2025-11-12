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

# Helper function to get API key (you'll need to implement this)
def get_openai_api_key():
    """Get OpenAI API key from environment or configuration"""
    return os.environ.get('OPENAI_API_KEY', '')

# Initialize the OpenAI client
openai_api_key = get_openai_api_key()
client = OpenAI(api_key=openai_api_key)

MODEL = "gpt-4"  # Using GPT-4o for better code generation capabilities

# Phoenix API Key for tracing
PHOENIX_API_KEY = "692a40cd57ca8e0f86a:57e4727"
os.environ["PHOENIX_CLIENT_HEADERS"] = f"api_key={PHOENIX_API_KEY}"
os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = "https://app.phoenix.arize.com"

# Configure the Phoenix tracer
PROJECT_NAME = "software-testing-agent"
tracer_provider = register(
    project_name=PROJECT_NAME,
    auto_instrument=True  # Auto-instrument based on installed dependencies
)

OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)
tracer = tracer_provider.get_tracer(__name__)

# Define schema for test cases
class TestCase(BaseModel):
    id: str = Field(..., description="Unique identifier for the test case")
    name: str = Field(..., description="Name of the test case")
    description: str = Field(..., description="Description of what the test case verifies")
    prerequisites: List[str] = Field(default_factory=list, description="Prerequisites for running the test")
    steps: List[str] = Field(..., description="Steps to execute the test")
    expected_results: List[str] = Field(..., description="Expected results for each step")
    priority: str = Field(..., description="Priority of the test (High, Medium, Low)")

# Tool 1: Generate Test Cases
TEST_CASE_GENERATION_PROMPT = """
Generate test cases for the following feature or component: {feature}

Requirements:
{requirements}

Additional context:
{context}

Generate comprehensive test cases that cover various scenarios including happy paths, edge cases, and error conditions.
"""

@tracer.tool()
def generate_test_cases(feature: str, requirements: str, context: str = "") -> str:
    """Generate test cases for a given feature based on requirements"""
    try:
        formatted_prompt = TEST_CASE_GENERATION_PROMPT.format(
            feature=feature,
            requirements=requirements,
            context=context
        )

        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": formatted_prompt}],
        )
        
        return response.choices[0].message.content
    except Exception as e:
        return f"Error generating test cases: {str(e)}"

# Tool 2: Create Test Data
TEST_DATA_GENERATION_PROMPT = """
Generate test data for the following test scenario: {scenario}

Data requirements:
{data_requirements}

Please provide test data in the following format: {format}
"""

@tracer.tool()
def create_test_data(scenario: str, data_requirements: str, format: str = "JSON") -> str:
    """Create test data for test scenarios"""
    try:
        formatted_prompt = TEST_DATA_GENERATION_PROMPT.format(
            scenario=scenario,
            data_requirements=data_requirements,
            format=format
        )

        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": formatted_prompt}],
        )
        
        return response.choices[0].message.content
    except Exception as e:
        return f"Error creating test data: {str(e)}"

# Tool 3: Write Test Automation Code
TEST_AUTOMATION_PROMPT = """
Write automated test code for the following test case:

Test Case:
{test_case}

Test Framework: {framework}
Programming Language: {language}

Additional requirements:
{requirements}

Please include appropriate assertions, setup, and teardown logic.
"""

@tracer.tool()
def write_test_automation(test_case: str, framework: str = "pytest", language: str = "python", requirements: str = "") -> str:
    """Write test automation code based on a test case description"""
    try:
        formatted_prompt = TEST_AUTOMATION_PROMPT.format(
            test_case=test_case,
            framework=framework,
            language=language,
            requirements=requirements
        )

        with tracer.start_as_current_span("generate_test_code", openinference_span_kind="chain") as span:
            span.set_input(formatted_prompt)
            
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": formatted_prompt}],
            )
            
            result = response.choices[0].message.content
            span.set_output(value=result)
            span.set_status(StatusCode.OK)
            
        # Extract code from markdown if present
        code = result
        if "```" in result:
            code_blocks = result.split("```")
            for i in range(1, len(code_blocks), 2):
                if code_blocks[i].startswith("python"):
                    code = code_blocks[i][6:].strip()
                    break
        
        # Save the code to a file
        test_filename = f"test_{uuid.uuid4().hex[:8]}.py"
        with open(test_filename, "w") as f:
            f.write(code)
        
        return f"Test code written to {test_filename}:\n\n{code}"
    except Exception as e:
        return f"Error writing test automation: {str(e)}"

# Tool 4: Execute Tests
@tracer.tool()
def execute_tests(test_file: str = None, test_dir: str = None, additional_args: str = "") -> str:
    """Execute the specified tests using pytest"""
    try:
        with tracer.start_as_current_span("execute_tests", openinference_span_kind="chain") as span:
            command = ["pytest"]
            
            if test_file:
                command.append(test_file)
            elif test_dir:
                command.append(test_dir)
            else:
                command.append(".")
                
            # Add verbosity and any additional arguments
            command.extend(["-v"])
            if additional_args:
                command.extend(additional_args.split())
                
            span.set_input(str(command))
            
            # Execute the pytest command and capture output
            result = subprocess.run(
                command,
                capture_output=True,
                text=True
            )
            
            output = result.stdout + "\n" + result.stderr
            span.set_output(value=output)
            
            if result.returncode == 0:
                span.set_status(StatusCode.OK)
            else:
                span.set_status(StatusCode.ERROR)
                
            return output
    except Exception as e:
        return f"Error executing tests: {str(e)}"

# Tool 5: Test Analysis
TEST_ANALYSIS_PROMPT = """
Analyze the following test results and provide insights:

Test Results:
{test_results}

Please provide:
1. Summary of test pass/fail status
2. Analysis of failure patterns (if any)
3. Recommendations for fixing failures
4. Suggestions for improving test coverage
"""

@tracer.tool()
def analyze_test_results(test_results: str) -> str:
    """Analyze test results and provide insights"""
    try:
        formatted_prompt = TEST_ANALYSIS_PROMPT.format(test_results=test_results)

        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": formatted_prompt}],
        )
        
        return response.choices[0].message.content
    except Exception as e:
        return f"Error analyzing test results: {str(e)}"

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
                model=MODEL,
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
requirements = f"Include the following details for each test case: C_ID, Requirement ID, TC_Description, Precondition, Steps, Expected Result."
context = f"Uber App. Uber is a ride booking application"

# Example usage
if __name__ == "__main__":
    result = start_main_span([
        {
            "role": "user",
            "content": f"Can you write test cases for {feature}? Requirements: {requirements}. Context: {context}."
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