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

from tools import (
    generate_test_cases,
    create_test_data,
    write_test_automation,
    execute_tests,
    analyze_test_results,
    index_pdf_documents,
    query_pdf_documents,
    create_jira_ticket,
    get_jira_issue_types,
    search_jira_tickets
)

PHOENIX_API_KEY = os.getenv("PHOENIX_API_KEY")
DIAL_API_KEY = os.getenv("DIAL_API_KEY")
PHOENIX_EVAL_PROJECT = os.getenv("PHOENIX_EVAL_PROJECT")  ;# software-testing-agent-demo_1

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
    },
    {
        "type": "function",
        "function": {
            "name": "index_pdf_documents",
            "description": "Index all PDF documents in a directory for RAG queries",
            "parameters": {
                "type": "object",
                "properties": {
                    "pdf_directory": {"type": "string", "description": "Directory path containing PDF files to index"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "query_pdf_documents",
            "description": "Query indexed PDF documents using RAG and return an AI-generated answer",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Question to ask about the PDF documents"},
                    "top_k": {"type": "integer", "description": "Number of top relevant documents to retrieve"}
                },
                "required": ["question"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_jira_ticket",
            "description": "Create a JIRA ticket (user story, bug, task, etc.)",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Brief title of the ticket"},
                    "description": {"type": "string", "description": "Detailed description of the ticket"},
                    "issue_type": {"type": "string", "description": "Type of issue (Story, Bug, Task, Epic, etc.)"},
                    "priority": {"type": "string", "description": "Priority level (Highest, High, Medium, Low, Lowest)"},
                    "assignee": {"type": "string", "description": "Username or email of assignee"},
                    "labels": {"type": "array", "items": {"type": "string"}, "description": "List of labels to add"},
                    "components": {"type": "array", "items": {"type": "string"}, "description": "List of component names"},
                    "epic_link": {"type": "string", "description": "Key of epic to link to"},
                    "story_points": {"type": "integer", "description": "Story points estimate"}
                },
                "required": ["summary", "description"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_jira_issue_types",
            "description": "Get available issue types for a JIRA project",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_key": {"type": "string", "description": "JIRA project key"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_jira_tickets",
            "description": "Search JIRA tickets using JQL (JIRA Query Language)",
            "parameters": {
                "type": "object",
                "properties": {
                    "jql": {"type": "string", "description": "JQL query string"},
                    "max_results": {"type": "integer", "description": "Maximum number of results to return"}
                },
                "required": ["jql"]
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
    "analyze_test_results": analyze_test_results,
    "index_pdf_documents": index_pdf_documents,
    "query_pdf_documents": query_pdf_documents,
    "create_jira_ticket": create_jira_ticket,
    "get_jira_issue_types": get_jira_issue_types,
    "search_jira_tickets": search_jira_tickets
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
        - index_pdf_documents: Index PDF documents for knowledge retrieval
        - query_pdf_documents: Query indexed PDF documents using RAG
        - create_jira_ticket: Create JIRA tickets (user stories, bugs, tasks)
        - get_jira_issue_types: Get available JIRA issue types for a project
        - search_jira_tickets: Search JIRA tickets using JQL

    Use the available tools to assist with testing tasks, document queries, and JIRA operations. Always explain your testing approach and rationale.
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

rag_user_query = f"What testing strategies and methodologies are mentioned in the PDF documents?. \
                   Please return the top 5 relevant documents and provide a summary of the findings."

rag_testing_query = f"Can you query the indexed PDF documents for information  \
                     call other tools to idex the PDF documents if not already indexed and store in vector db\
                     and retrive from the indexed documents to answer user uqery {rag_user_query}." 



import os
print(f"Current directory: {os.getcwd()}")
print(f"my_pdfs exists: {os.path.exists('my_pdfs')}")
print(f"./my_pdfs exists: {os.path.exists('./my_pdfs')}")
print(f"Directory contents: {os.listdir('.')}")
my_pdfs_path = os.path.join(os.getcwd(), "BA_Agent_Testing")
# set the current working directory to the path where the PDFs are located
os.chdir(my_pdfs_path)
# check if the directory exists
print(f"Changed directory to: {my_pdfs_path}")
print(f"Current directory: {os.getcwd()}")
print(f"my_pdfs_path: {my_pdfs_path}")
print(f"my_pdfs exists: {os.path.exists('my_pdfs')}")
print(f"./my_pdfs exists: {os.path.exists('./my_pdfs')}")


# Example usage
if __name__ == "__main__":
    result = start_main_span([
        {
            "role": "user",
            "content": rag_testing_query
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

# # Print the final response specifically
# print("\n" + "="*50)
# print("FINAL RESPONSE:")
# print("="*50)
# final_message = [msg for msg in result if msg["role"] == "assistant"][-1]
# print(final_message["content"])