# tools_opik.py
from openai import OpenAI
import pandas as pd
import json
import os
import subprocess
import uuid
from typing import List, Dict, Any, Optional
import traceback

# Opik imports for tracing
from opik import track, Opik
from opik.integrations.openai import track_openai
from openai import AzureOpenAI

# Initialize Opik client
# Set your Opik API key in environment variable or directly
os.environ["OPIK_API_KEY"] = "ORCUCsiPVrZuGcj3WRrk9NeAF"
project_name = "TestingAgents_1"
opik_client = Opik(project_name=project_name)

api_key = os.getenv("OPENAI_API_KEY")



# Initialize OpenAI client with timeout configuration
client = OpenAI(
    api_key=api_key,
    timeout=300,  # Set timeout to 300 seconds
    max_retries=3   # Add retry logic
)

# Track OpenAI calls with Opik
tracked_client = track_openai(client, project_name=project_name)


#MODEL1 = "gpt-5-mini"
#MODEL1 = "gpt-4.1-mini"
MODEL1 = "gpt-3.5-turbo"



# Tool 1: Generate Test Cases
TEST_CASE_GENERATION_PROMPT = """
Generate test cases based on the following:

Feature: {feature}
Requirements: {requirements}

Context: {context}

Format:
1. Test Case ID
2. Description
3. Preconditions
4. Steps
5. Expected Results

Provide at least one happy path, one edge case, and one error path. 

"""

@track(project_name=project_name, name="generate_test_cases")
def generate_test_cases(feature: str, requirements: str, context: str = "") -> str:
    """Generate test cases for a given feature based on requirements"""
    try:
        formatted_prompt = TEST_CASE_GENERATION_PROMPT.format(
            feature=feature,
            requirements=requirements,
            context=context
        )

        response = tracked_client.chat.completions.create(
            model=MODEL1,
            messages=[{"role": "user", "content": formatted_prompt}],
        )
        
        return response.choices[0].message.content
    except Exception as e:
        error_msg = f"Error generating test cases: {str(e)}\n{traceback.format_exc()}"
        return error_msg


# Tool 2: Create Test Data
TEST_DATA_GENERATION_PROMPT = """
Generate test data for the following test scenario: {scenario}

Data requirements:
{data_requirements}

Please provide test data in the following format: {format}
"""

@track(project_name=project_name, name="create_test_data")
def create_test_data(scenario: str, data_requirements: str, format: str = "JSON") -> str:
    """Create test data for test scenarios"""
    try:
        formatted_prompt = TEST_DATA_GENERATION_PROMPT.format(
            scenario=scenario,
            data_requirements=data_requirements,
            format=format
        )

        response = tracked_client.chat.completions.create(
            model=MODEL1,
            messages=[{"role": "user", "content": formatted_prompt}],
        )
        
        return response.choices[0].message.content
    except Exception as e:
        error_msg = f"Error creating test data: {str(e)}\n{traceback.format_exc()}"
        return error_msg


# Tool 3: Write Test Automation Code
TEST_AUTOMATION_PROMPT = """
Always Write automated test code for the following test case:

If no details are provided, use the general framework guidance. do not ask for clarification.

Test Case:
{test_case}

Test Framework: {framework}
Programming Language: {language}

Additional requirements:
{requirements}

Please include appropriate assertions, setup, and teardown logic. 
Also, provide dummy URL and ask you to replace it with actual URL.
"""

@track(project_name=project_name, name="write_test_automation")
def write_test_automation(test_case: str, framework: str = "pytest", language: str = "python", requirements: str = "") -> str:
    """Write test automation code based on a test case description. Write only the code. Do not write anything else."""
    try:
        formatted_prompt = TEST_AUTOMATION_PROMPT.format(
            test_case=test_case,
            framework=framework,
            language=language,
            requirements=requirements
        )

        response = tracked_client.chat.completions.create(
            model=MODEL1,
            messages=[{"role": "user", "content": formatted_prompt}],
        )
        
        result = response.choices[0].message.content
        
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
        
        final_result = f"Test code written to {test_filename}:\n\n{code}"
        return final_result
    except Exception as e:
        error_msg = f"Error writing test automation: {str(e)}\n{traceback.format_exc()}"
        return error_msg

# Tool 4: Execute Tests
@track(project_name=project_name, name="execute_tests")
def execute_tests(test_file: str = None, test_dir: str = None, additional_args: str = "") -> str:
    """Execute the specified tests using pytest"""
    try:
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
        
        # Execute the pytest command and capture output
        result = subprocess.run(
            command,
            capture_output=True,
            text=True
        )
        
        output = f"Command: {' '.join(command)}\n\n{result.stdout}\n\n{result.stderr}"
        return output
    except Exception as e:
        error_msg = f"Error executing tests: {str(e)}\n{traceback.format_exc()}"
        return error_msg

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

@track(project_name=project_name, name="analyze_test_results")
def analyze_test_results(test_results: str) -> str:
    """Analyze test results and provide insights"""
    try:
        formatted_prompt = TEST_ANALYSIS_PROMPT.format(test_results=test_results)

        response = tracked_client.chat.completions.create(
            model=MODEL1,
            messages=[{"role": "user", "content": formatted_prompt}],
        )
        
        result = response.choices[0].message.content
        return result
    except Exception as e:
        error_msg = f"Error analyzing test results: {str(e)}\n{traceback.format_exc()}"
        return error_msg