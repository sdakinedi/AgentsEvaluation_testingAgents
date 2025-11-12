# tools.py
from openai import OpenAI
import pandas as pd
import json
import os
import subprocess
import uuid
from typing import List, Dict, Any, Optional
import traceback

import phoenix as px
from phoenix.otel import register
from opentelemetry.trace import Status, StatusCode
from openinference.instrumentation.openai import OpenAIInstrumentor

# Phoenix API Key for tracing
PHOENIX_API_KEY = "692a40cd57ca8e0f86a:57e4727"
os.environ["PHOENIX_CLIENT_HEADERS"] = f"api_key={PHOENIX_API_KEY}"
os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = "https://app.phoenix.arize.com"

# Get tracer from the main module
PROJECT_NAME = "software-testing-agent"
tracer_provider = register(
    project_name=PROJECT_NAME,
    auto_instrument=True  # Auto-instrument based on installed dependencies
)

OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)
tracer = tracer_provider.get_tracer(__name__)

# Initialize the OpenAI client
client = OpenAI(api_key=os.environ.get('OPENAI_API_KEY'))
MODEL = "gpt-4o"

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
        return f"Error generating test cases: {str(e)}\n{traceback.format_exc()}"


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
        return f"Error creating test data: {str(e)}\n{traceback.format_exc()}"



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
    """Write test automation code based on a test case description. Wrie only the code. Do not write anything else."""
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
        
        from datetime import datetime
        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        test_filename = f"test_{timestamp}.py"

        # Save the code to a file in the current directory
        with open(test_filename, "w") as f:
            f.write(code)


        # Save the code to a file
        test_filename = f"test_{uuid.uuid4().hex[:8]}.py"
        with open(test_filename, "w") as f:
            f.write(code)
        
        return f"Test code written to {test_filename}:\n\n{code}"
    except Exception as e:
        return f"Error writing test automation: {str(e)}\n{traceback.format_exc()}"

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
            
            output = f"Command: {' '.join(command)}\n\n{result.stdout}\n\n{result.stderr}"
            span.set_output(value=output)
            
            if result.returncode == 0:
                span.set_status(StatusCode.OK)
            else:
                span.set_status(StatusCode.ERROR)
                
            return output
    except Exception as e:
        return f"Error executing tests: {str(e)}\n{traceback.format_exc()}"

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
        return f"Error analyzing test results: {str(e)}\n{traceback.format_exc()}"