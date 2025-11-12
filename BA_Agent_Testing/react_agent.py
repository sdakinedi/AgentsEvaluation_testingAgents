import os
import json
from typing import List, Dict, Any, Optional
from openai import OpenAI

from openai import AzureOpenAI

# Phoenix and OpenInference imports for tracing
import phoenix as px
from phoenix.otel import register
from openinference.instrumentation.openai import OpenAIInstrumentor
from openinference.semconv.trace import SpanAttributes
from opentelemetry.trace import Status, StatusCode
from openinference.instrumentation import TracerProvider

from tools import *

# Initialize the OpenAI client
api_key = "d99c6d76e9b2438ea40741d7c1f7c357"

client = AzureOpenAI(
  api_key = api_key, # Put your API key here
  api_version = "2024-02-01", #tool_choice value as required is enabled only for api versions 2024-06-01 and later'
  azure_endpoint = "https://ai-proxy.lab.epam.com"
)

MODEL="gpt-35-turbo"
MODEL1="gpt-4o"

# Phoenix API Key for tracing
PHOENIX_API_KEY = "692a40cd57ca8e0f86a:57e4727"
os.environ["PHOENIX_CLIENT_HEADERS"] = f"api_key={PHOENIX_API_KEY}"
os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = "https://app.phoenix.arize.com"

# Configure the Phoenix tracer
PROJECT_NAME = "software-testing-react-agent"
tracer_provider = register(
    project_name=PROJECT_NAME,
    auto_instrument=True  # Auto-instrument based on installed dependencies
)

OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)
tracer = tracer_provider.get_tracer(__name__)

# Define your tools
tools = [
    {
        "type": "function",
        "function": {
            "name": "generate_test_case",
            "description": "Generate test cases for a given feature or functionality",
            "parameters": {
                "type": "object",
                "properties": {
                    "feature": {
                        "type": "string",
                        "description": "The feature or functionality to generate test cases for"
                    },
                    "complexity": {
                        "type": "string",
                        "enum": ["basic", "advanced", "comprehensive"],
                        "description": "The complexity level of test cases to generate"
                    }
                },
                "required": ["feature"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "generate_test_data",
            "description": "Generate test data for testing scenarios",
            "parameters": {
                "type": "object",
                "properties": {
                    "scenario": {
                        "type": "string",
                        "description": "The scenario to generate test data for"
                    },
                    "data_types": {
                        "type": "array",
                        "items": {
                            "type": "string"
                        },
                        "description": "Types of data to generate (e.g., user locations, payment info)"
                    },
                    "size": {
                        "type": "integer",
                        "description": "Number of data samples to generate"
                    }
                },
                "required": ["scenario"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_automation_code",
            "description": "Write automation code for test execution",
            "parameters": {
                "type": "object",
                "properties": {
                    "test_case": {
                        "type": "string",
                        "description": "Description of test case to automate"
                    },
                    "language": {
                        "type": "string",
                        "enum": ["python", "javascript", "java"],
                        "description": "Programming language to use"
                    }
                },
                "required": ["test_case"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "exec_code",
            "description": "Execute the automation code",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Code to execute"
                    },
                    "environment": {
                        "type": "string",
                        "enum": ["dev", "staging", "production"],
                        "description": "Environment to execute the code in"
                    }
                },
                "required": ["code"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "evaluate_results",
            "description": "Evaluate test results",
            "parameters": {
                "type": "object",
                "properties": {
                    "results": {
                        "type": "string",
                        "description": "Test execution results to evaluate"
                    }
                },
                "required": ["results"]
            }
        }
    }
]

# Mock functions for tool execution
def generate_test_case(feature, complexity="advanced"):
    """Mock implementation of generate_test_case tool"""
    return {
        "test_cases": [
            {
                "id": "TC001",
                "name": f"Test {feature} basic flow",
                "description": f"Verify the basic flow of {feature}",
                "steps": ["Step 1", "Step 2", "Step 3"],
                "expected_results": ["Result 1", "Result 2", "Result 3"]
            },
            {
                "id": "TC002",
                "name": f"Test {feature} edge cases",
                "description": f"Verify edge cases of {feature}",
                "steps": ["Step 1", "Step 2", "Step 3"],
                "expected_results": ["Result 1", "Result 2", "Result 3"]
            }
        ]
    }

def generate_test_data(scenario, data_types=None, size=5):
    """Mock implementation of generate_test_data tool"""
    if data_types is None:
        data_types = ["default"]
    
    return {
        "data": [{"type": data_type, "value": f"Sample data {i} for {scenario}"} 
                for data_type in data_types for i in range(size)]
    }

def write_automation_code(test_case, language="python"):
    """Mock implementation of write_automation_code tool"""
    return {
        "code": f"""
# Automation code for {test_case}
def test_{test_case.lower().replace(' ', '_')}():
    # Setup
    print("Setting up test environment")
    
    # Test execution
    print("Executing test steps")
    
    # Verification
    assert True, "Test passed"
"""
    }

def exec_code(code, environment="dev"):
    """Mock implementation of exec_code tool"""
    return {
        "execution_result": "Test executed successfully",
        "passed": True,
        "logs": ["Log line 1", "Log line 2", "Log line 3"]
    }

def evaluate_results(results):
    """Mock implementation of evaluate_results tool"""
    return {
        "evaluation": "All tests passed successfully",
        "metrics": {
            "pass_rate": 100,
            "execution_time": 2.5,
            "coverage": 85
        }
    }

# Tool execution router with tracing
@tracer.chain()
def execute_tool(tool_name: str, tool_args: Dict[str, Any]) -> Dict[str, Any]:
    """Execute the appropriate tool based on the tool name and arguments"""
    with tracer.start_as_current_span(f"execute_tool_{tool_name}", openinference_span_kind="tool") as span:
        span.set_input(value=tool_args)
        
        if tool_name == "generate_test_case":
            result = generate_test_case(**tool_args)
        elif tool_name == "generate_test_data":
            result = generate_test_data(**tool_args)
        elif tool_name == "write_automation_code":
            result = write_automation_code(**tool_args)
        elif tool_name == "exec_code":
            result = exec_code(**tool_args)
        elif tool_name == "evaluate_results":
            result = evaluate_results(**tool_args)
        else:
            result = {"error": f"Unknown tool: {tool_name}"}
            
        span.set_output(value=result)
        span.set_status(StatusCode.OK)
        return result

# ReAct Agent implementation with tracing
def run_react_agent(user_input: str, max_iterations: int = 10) -> List[Dict[str, Any]]:
    """
    Run the ReAct agent to process the user input with tracing
    
    Args:
        user_input: The user's query or request
        max_iterations: Maximum number of reasoning/action iterations
        
    Returns:
        List of messages exchanged during the conversation
    """
    # Start the main agent span
    with tracer.start_as_current_span("ReActAgentRun", openinference_span_kind="agent") as main_span:
        messages = [
            {
                "role": "system",
                "content": """You are a software testing agent that follows the ReAct (Reasoning and Acting) paradigm. 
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
                        - generate_test_data: Generate test data for testing scenarios
                        - write_automation_code: Write automation code for test execution
                        - exec_code: Execute the automation code
                        - evaluate_results: Evaluate test results
                        """
            },
            {
                "role": "user",
                "content": user_input
            }
        ]
        
        main_span.set_input(value=messages)
        
        all_messages = messages.copy()
        iteration = 0
        
        while iteration < max_iterations:
            # Get model response with tracing
            with tracer.start_as_current_span("router_call", openinference_span_kind="chain") as router_span:
                router_span.set_input(value=messages)
                
                response = client.chat.completions.create(
                    model=MODEL1,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto"
                )
                
                assistant_message = response.choices[0].message
                messages.append(assistant_message.model_dump())
                all_messages.append(assistant_message.model_dump())
                
                router_span.set_output(value=assistant_message.model_dump())
                router_span.set_status(StatusCode.OK)
            
            # Check if the model called a tool
            if assistant_message.tool_calls:
                # Start a tool calls span
                with tracer.start_as_current_span("tool_calls", openinference_span_kind="chain") as tool_span:
                    tool_calls_input = assistant_message.tool_calls
                    tool_span.set_input(value=tool_calls_input)
                    
                    tool_results = []
                    for tool_call in assistant_message.tool_calls:
                        # Extract tool details
                        tool_name = tool_call.function.name
                        tool_args = json.loads(tool_call.function.arguments)
                        
                        # Execute the tool
                        tool_result = execute_tool(tool_name, tool_args)
                        tool_results.append(tool_result)
                        
                        # Add the tool response to the messages
                        tool_response = {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "name": tool_name,
                            "content": json.dumps(tool_result)
                        }
                        
                        messages.append(tool_response)
                        all_messages.append(tool_response)
                    
                    tool_span.set_output(value=tool_results)
                    tool_span.set_status(StatusCode.OK)
            else:
                # No more tool calls, agent has finished
                break
                
            iteration += 1
        
        main_span.set_output(value=all_messages)
        main_span.set_status(StatusCode.OK)
        return all_messages

# Start the agent with tracing
def start_main_span(user_query: str) -> List[Dict[str, Any]]:
    """Start the main agent span and run the agent"""
    print("Starting ReAct agent with query:", user_query)
    
    with tracer.start_as_current_span("ReactAgentSession", openinference_span_kind="agent") as span:
        span.set_input(value=user_query)
        ret = run_react_agent(user_query)
        print("Main span completed with return value")
        span.set_output(value=ret)
        span.set_status(StatusCode.OK)
        return ret

# Example usage
def main():
    user_query = "Generate test cases for ride booking from A to B on Uber"
    conversation = start_main_span(user_query)
    
    # Print the conversation
    for message in conversation:
        role = message.get("role")
        if role == "user":
            print(f"\nUser: {message.get('content')}")
        elif role == "system":
            print(f"\nSystem: {message.get('content')}")
        elif role == "assistant":
            if "tool_calls" in message and message.get("tool_calls"):
                for tool_call in message.get("tool_calls"):
                    print(f"\nAssistant (Thinking): {message.get('content')}")
                    print(f"Assistant (Action): {tool_call.get('function')}")
                    
            else:
                print(f"\nAssistant: {message.get('content')}")
        elif role == "tool":
            print(f"\nTool ({message.get('name')}): {message.get('content')}")

if __name__ == "__main__":
    main()