# tools.py
from openai import OpenAI
import pandas as pd
import json
import os
import subprocess
import uuid
from typing import List, Dict, Any, Optional
import traceback
from datetime import datetime

# New imports for RAG and JIRA tools
import PyPDF2
import requests
from requests.auth import HTTPBasicAuth
import base64
from pathlib import Path
import chromadb
from chromadb.config import Settings
import numpy as np
from sentence_transformers import SentenceTransformer
import glob

import phoenix as px
from phoenix.otel import register
from opentelemetry.trace import Status, StatusCode
from openinference.instrumentation.openai import OpenAIInstrumentor
from langchain_openai.chat_models import AzureChatOpenAI
from openai import AzureOpenAI


PHOENIX_API_KEY = os.getenv("PHOENIX_API_KEY")
PHOENIX_EVAL_PROJECT = os.getenv("PHOENIX_EVAL_PROJECT")

# Phoenix API Key for tracing
os.environ["PHOENIX_CLIENT_HEADERS"] = f"api_key={PHOENIX_API_KEY}"
os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = "https://app.phoenix.arize.com"

# Get tracer from the main module
PROJECT_NAME = PHOENIX_EVAL_PROJECT
tracer_provider = register(
    project_name=PROJECT_NAME,
    auto_instrument=True  # Auto-instrument based on installed dependencies
)

OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)
tracer = tracer_provider.get_tracer(__name__)

api_key = os.getenv("DIAL_API_KEY")

client = AzureOpenAI(
  api_key = api_key,
  api_version = "2024-02-01",
  azure_endpoint = "https://ai-proxy.lab.epam.com"
)

MODEL="gpt-35-turbo"
MODEL1="gpt-4o"

# Initialize sentence transformer for embeddings
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
#embedding_model = MODEL1

# Initialize ChromaDB client
chroma_client = chromadb.Client(Settings(
    persist_directory="./chroma_db",
    anonymized_telemetry=False
))

# JIRA Configuration - Set these environment variables
JIRA_URL = os.getenv("JIRA_URL", "https://your-domain.atlassian.net")
JIRA_USERNAME = os.getenv("JIRA_USERNAME")
JIRA_API_TOKEN = os.getenv("JIRA_API_TOKEN")
JIRA_PROJECT_KEY = os.getenv("JIRA_PROJECT_KEY", "TEST")

# =============================================================================
# EXISTING TESTING TOOLS
# =============================================================================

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
    """Write test automation code based on a test case description. Write only the code. Do not write anything else."""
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
        
        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        test_filename = f"test_{timestamp}.py"

        # Save the code to a file in the current directory
        with open(test_filename, "w") as f:
            f.write(code)
        
        return f"Test code written to {test_filename}:\n\n{code}"
    except Exception as e:
        return f"Error writing test automation: {str(e)}\n{traceback.format_exc()}"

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

# =============================================================================
# NEW RAG TOOL FOR PDF READING
# =============================================================================

class PDFRAGTool:
    def __init__(self, pdf_directory: str = "./pdfs", collection_name: str = "pdf_documents"):
        self.pdf_directory = pdf_directory
        self.collection_name = collection_name
        self.collection = None
        self._initialize_collection()
    
    def _initialize_collection(self):
        """Initialize or get existing ChromaDB collection"""
        try:
            self.collection = chroma_client.get_collection(name=self.collection_name)
        except:
            self.collection = chroma_client.create_collection(
                name=self.collection_name,
                metadata={"description": "PDF document chunks for RAG"}
            )
    
    def _extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from a PDF file"""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
                return text
        except Exception as e:
            return f"Error reading PDF {pdf_path}: {str(e)}"
    
    def _chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """Split text into overlapping chunks"""
        if len(text) <= chunk_size:
            return [text]
        
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - overlap
            if start >= len(text):
                break
        return chunks
    
    def index_pdfs(self, pdf_directory: str = None) -> str:
        """Index all PDFs in the specified directory"""
        try:
            directory = pdf_directory or self.pdf_directory
            if not os.path.exists(directory):
                return f"Directory {directory} does not exist"
            
            pdf_files = glob.glob(os.path.join(directory, "*.pdf"))
            if not pdf_files:
                return f"No PDF files found in {directory}"
            
            indexed_count = 0
            for pdf_file in pdf_files:
                try:
                    # Extract text from PDF
                    text = self._extract_text_from_pdf(pdf_file)
                    if text.startswith("Error"):
                        continue
                    
                    # Chunk the text
                    chunks = self._chunk_text(text)
                    
                    # Create embeddings and store in ChromaDB
                    file_name = os.path.basename(pdf_file)
                    for i, chunk in enumerate(chunks):
                        chunk_id = f"{file_name}_chunk_{i}"
                        embedding = embedding_model.encode(chunk).tolist()
                        
                        self.collection.add(
                            embeddings=[embedding],
                            documents=[chunk],
                            metadatas=[{"source": file_name, "chunk_id": i}],
                            ids=[chunk_id]
                        )
                    
                    indexed_count += 1
                except Exception as e:
                    print(f"Error indexing {pdf_file}: {str(e)}")
                    continue
            
            return f"Successfully indexed {indexed_count} PDF files with {len(chunks)} total chunks"
        
        except Exception as e:
            return f"Error indexing PDFs: {str(e)}\n{traceback.format_exc()}"
    
    def query_documents(self, query: str, top_k: int = 5) -> List[Dict]:
        """Query the indexed documents"""
        try:
            query_embedding = embedding_model.encode(query).tolist()
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k
            )
            
            retrieved_docs = []
            for i in range(len(results['documents'][0])):
                retrieved_docs.append({
                    'content': results['documents'][0][i],
                    'source': results['metadatas'][0][i]['source'],
                    'chunk_id': results['metadatas'][0][i]['chunk_id'],
                    'distance': results['distances'][0][i]
                })
            
            return retrieved_docs
        except Exception as e:
            return [{'error': f"Error querying documents: {str(e)}"}]

# Initialize PDF RAG tool
pdf_rag = PDFRAGTool()

@tracer.tool()
def index_pdf_documents(pdf_directory: str = "./my_pdfs") -> str:
    """Index all PDF documents in the specified directory for RAG queries"""
    try:
        with tracer.start_as_current_span("index_pdfs", openinference_span_kind="chain") as span:
            span.set_input(pdf_directory)
            result = pdf_rag.index_pdfs(pdf_directory)
            span.set_output(value=result)
            span.set_status(StatusCode.OK)
            return result
    except Exception as e:
        return f"Error indexing PDF documents: {str(e)}\n{traceback.format_exc()}"

RAG_QUERY_PROMPT = """
Based on the following context retrieved from PDF documents, answer the user's question:

Context:
{context}

Question: {question}

Please provide a comprehensive answer based on the context. If the context doesn't contain enough information to answer the question, please state that clearly.
"""

@tracer.tool()
def query_pdf_documents(question: str, top_k: int = 5) -> str:
    """Query indexed PDF documents using RAG and return an AI-generated answer"""
    try:
        with tracer.start_as_current_span("rag_query", openinference_span_kind="chain") as span:
            span.set_input(question)
            
            # Retrieve relevant documents
            retrieved_docs = pdf_rag.query_documents(question, top_k)
            
            if not retrieved_docs or 'error' in retrieved_docs[0]:
                return "No documents found or error in retrieval. Please make sure PDFs are indexed first."
            
            # Format context from retrieved documents
            context = "\n\n".join([
                f"Source: {doc['source']}\nContent: {doc['content']}"
                for doc in retrieved_docs
            ])
            
            # Generate answer using LLM
            formatted_prompt = RAG_QUERY_PROMPT.format(
                context=context,
                question=question
            )
            
            response = client.chat.completions.create(
                model=MODEL1,  # Use GPT-4o for better reasoning
                messages=[{"role": "user", "content": formatted_prompt}],
            )
            
            answer = response.choices[0].message.content
            
            # Add source information
            sources = list(set([doc['source'] for doc in retrieved_docs]))
            answer += f"\n\nSources: {', '.join(sources)}"
            
            span.set_output(value=answer)
            span.set_status(StatusCode.OK)
            
            return answer
            
    except Exception as e:
        return f"Error querying PDF documents: {str(e)}\n{traceback.format_exc()}"

# =============================================================================
# NEW JIRA TICKET CREATION TOOL
# =============================================================================

@tracer.tool()
def create_jira_ticket(
    summary: str,
    description: str,
    issue_type: str = "Story",
    priority: str = "Medium",
    assignee: str = None,
    labels: List[str] = None,
    components: List[str] = None,
    epic_link: str = None,
    story_points: int = None,
    custom_fields: Dict[str, Any] = None
) -> str:
    """
    Create a JIRA ticket (user story, bug, task, etc.)
    
    Args:
        summary: Brief title of the ticket
        description: Detailed description of the ticket
        issue_type: Type of issue (Story, Bug, Task, Epic, etc.)
        priority: Priority level (Highest, High, Medium, Low, Lowest)
        assignee: Username or email of assignee
        labels: List of labels to add
        components: List of component names
        epic_link: Key of epic to link to
        story_points: Story points estimate
        custom_fields: Dictionary of custom field IDs and values
    """
    try:
        with tracer.start_as_current_span("create_jira_ticket", openinference_span_kind="chain") as span:
            if not all([JIRA_URL, JIRA_USERNAME, JIRA_API_TOKEN]):
                return "JIRA configuration missing. Please set JIRA_URL, JIRA_USERNAME, and JIRA_API_TOKEN environment variables."
            
            # Build the issue data
            issue_data = {
                "fields": {
                    "project": {"key": JIRA_PROJECT_KEY},
                    "summary": summary,
                    "description": {
                        "type": "doc",
                        "version": 1,
                        "content": [
                            {
                                "type": "paragraph",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": description
                                    }
                                ]
                            }
                        ]
                    },
                    "issuetype": {"name": issue_type},
                    "priority": {"name": priority}
                }
            }
            
            # Add optional fields
            if assignee:
                issue_data["fields"]["assignee"] = {"accountId": assignee}
            
            if labels:
                issue_data["fields"]["labels"] = labels
            
            if components:
                issue_data["fields"]["components"] = [{"name": comp} for comp in components]
            
            if epic_link:
                issue_data["fields"]["parent"] = {"key": epic_link}
            
            if story_points:
                # This field ID might vary by JIRA instance
                issue_data["fields"]["customfield_10016"] = story_points
            
            if custom_fields:
                issue_data["fields"].update(custom_fields)
            
            span.set_input(json.dumps(issue_data, indent=2))
            
            # Make API request to create issue
            auth = HTTPBasicAuth(JIRA_USERNAME, JIRA_API_TOKEN)
            headers = {
                "Accept": "application/json",
                "Content-Type": "application/json"
            }
            
            response = requests.post(
                f"{JIRA_URL}/rest/api/3/issue",
                json=issue_data,
                headers=headers,
                auth=auth
            )
            
            if response.status_code == 201:
                result_data = response.json()
                ticket_key = result_data["key"]
                ticket_url = f"{JIRA_URL}/browse/{ticket_key}"
                
                result = f"✅ JIRA ticket created successfully!\n"
                result += f"Ticket Key: {ticket_key}\n"
                result += f"URL: {ticket_url}\n"
                result += f"Summary: {summary}\n"
                result += f"Type: {issue_type}\n"
                result += f"Priority: {priority}"
                
                span.set_output(value=result)
                span.set_status(StatusCode.OK)
                
                return result
            else:
                error_msg = f"Failed to create JIRA ticket. Status: {response.status_code}\n"
                error_msg += f"Response: {response.text}"
                
                span.set_output(value=error_msg)
                span.set_status(StatusCode.ERROR)
                
                return error_msg
                
    except Exception as e:
        error_msg = f"Error creating JIRA ticket: {str(e)}\n{traceback.format_exc()}"
        return error_msg

@tracer.tool()
def get_jira_issue_types(project_key: str = None) -> str:
    """Get available issue types for a JIRA project"""
    try:
        if not all([JIRA_URL, JIRA_USERNAME, JIRA_API_TOKEN]):
            return "JIRA configuration missing. Please set JIRA_URL, JIRA_USERNAME, and JIRA_API_TOKEN environment variables."
        
        project = project_key or JIRA_PROJECT_KEY
        auth = HTTPBasicAuth(JIRA_USERNAME, JIRA_API_TOKEN)
        headers = {"Accept": "application/json"}
        
        response = requests.get(
            f"{JIRA_URL}/rest/api/3/issue/createmeta/{project}/issuetypes",
            headers=headers,
            auth=auth
        )
        
        if response.status_code == 200:
            issue_types = response.json()
            result = f"Available issue types for project {project}:\n\n"
            for issue_type in issue_types:
                result += f"- {issue_type['name']}: {issue_type.get('description', 'No description')}\n"
            return result
        else:
            return f"Failed to get issue types. Status: {response.status_code}\nResponse: {response.text}"
            
    except Exception as e:
        return f"Error getting JIRA issue types: {str(e)}\n{traceback.format_exc()}"

@tracer.tool()
def search_jira_tickets(jql: str, max_results: int = 10) -> str:
    """Search JIRA tickets using JQL (JIRA Query Language)"""
    try:
        if not all([JIRA_URL, JIRA_USERNAME, JIRA_API_TOKEN]):
            return "JIRA configuration missing. Please set JIRA_URL, JIRA_USERNAME, and JIRA_API_TOKEN environment variables."
        
        auth = HTTPBasicAuth(JIRA_USERNAME, JIRA_API_TOKEN)
        headers = {"Accept": "application/json"}
        
        params = {
            "jql": jql,
            "maxResults": max_results,
            "fields": "key,summary,status,assignee,priority,created,updated"
        }
        
        response = requests.get(
            f"{JIRA_URL}/rest/api/3/search",
            headers=headers,
            auth=auth,
            params=params
        )
        
        if response.status_code == 200:
            data = response.json()
            issues = data.get("issues", [])
            
            if not issues:
                return f"No tickets found matching JQL: {jql}"
            
            result = f"Found {len(issues)} tickets matching JQL: {jql}\n\n"
            
            for issue in issues:
                fields = issue["fields"]
                assignee = fields.get("assignee", {})
                assignee_name = assignee.get("displayName", "Unassigned") if assignee else "Unassigned"
                
                result += f"🎫 {issue['key']}: {fields['summary']}\n"
                result += f"   Status: {fields['status']['name']}\n"
                result += f"   Priority: {fields['priority']['name']}\n"
                result += f"   Assignee: {assignee_name}\n"
                result += f"   Created: {fields['created'][:10]}\n"
                result += f"   URL: {JIRA_URL}/browse/{issue['key']}\n\n"
            
            return result
        else:
            return f"Failed to search JIRA tickets. Status: {response.status_code}\nResponse: {response.text}"
            
    except Exception as e:
        return f"Error searching JIRA tickets: {str(e)}\n{traceback.format_exc()}"

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_available_tools() -> Dict[str, str]:
    """Return a dictionary of all available tools and their descriptions"""
    tools = {
        # Testing Tools
        "generate_test_cases": "Generate test cases for a given feature based on requirements",
        "create_test_data": "Create test data for test scenarios",
        "write_test_automation": "Write test automation code based on a test case description",
        "execute_tests": "Execute the specified tests using pytest",
        "analyze_test_results": "Analyze test results and provide insights",
        
        # RAG Tools
        "index_pdf_documents": "Index all PDF documents in a directory for RAG queries",
        "query_pdf_documents": "Query indexed PDF documents using RAG and return an AI-generated answer",
        
        # JIRA Tools
        "create_jira_ticket": "Create a JIRA ticket (user story, bug, task, etc.)",
        "get_jira_issue_types": "Get available issue types for a JIRA project",
        "search_jira_tickets": "Search JIRA tickets using JQL (JIRA Query Language)"
    }
    return tools

def setup_environment():
    """Setup function to ensure all required directories exist"""
    os.makedirs("./pdfs", exist_ok=True)
    os.makedirs("./chroma_db", exist_ok=True)
    return "Environment setup complete"

if __name__ == "__main__":
    print("Available tools:")
    for tool_name, description in get_available_tools().items():
        print(f"- {tool_name}: {description}")
    
    print("\nSetting up environment...")
    print(setup_environment())




# Index PDFs first
result = index_pdf_documents("my_pdfs")
print(result)

# Query the indexed documents
answer = query_pdf_documents("What are the main features discussed in the documentation?")
print(answer)



# Create a user story
ticket = create_jira_ticket(
    summary="Implement user authentication",
    description="As a user, I want to be able to log in securely so that I can access my account",
    issue_type="Story",
    priority="High",
    labels=["authentication", "security"],
    story_points=5
)
print(ticket)