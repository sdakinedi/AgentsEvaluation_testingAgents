import warnings
warnings.filterwarnings('ignore')

import json
import phoenix as px
import os
from phoenix.otel import register
from openinference.instrumentation.openai import OpenAIInstrumentor
from openinference.semconv.trace import SpanAttributes
from opentelemetry.trace import Status, StatusCode
from openinference.instrumentation import TracerProvider
from tqdm import tqdm
from phoenix.evals import (
    TOOL_CALLING_PROMPT_TEMPLATE, 
    llm_classify,
    OpenAIModel
)
from phoenix.trace import SpanEvaluations
from phoenix.trace.dsl import SpanQuery
from openinference.instrumentation import suppress_tracing
import re
import pandas as pd

import nest_asyncio
nest_asyncio.apply()

PROJECT_NAME = "test-case-evaluation-tool"

# Add Phoenix API Key for tracing
PHOENIX_API_KEY = "692a40cd57ca8e0f86a:57e4727"
os.environ["PHOENIX_CLIENT_HEADERS"] = f"api_key={PHOENIX_API_KEY}"
os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = "https://app.phoenix.arize.com"

tracer_provider = register(
  project_name=PROJECT_NAME,
  auto_instrument=True
)

try:
    OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)
except Exception as e:
    print(f"Note: {e}")

tracer = tracer_provider.get_tracer(__name__)

# Import your router and tools
from main import *
from tools import *

# Extract the spans from the generate_test_cases tool
query = SpanQuery().where(
    "name == 'generate_test_cases'"
).select(
    test_cases="output.value",
    feature="input.feature",
    requirements="input.requirements",
    context="input.context"
)

# Fetch data from Phoenix
test_cases_df = px.Client().query_spans(query, 
                                       project_name=PROJECT_NAME, 
                                       timeout=None)

if not test_cases_df.empty:
    # Define evaluation functions
    def evaluate_test_cases_structure(test_cases):
        """
        Evaluate if the test cases follow proper structure with test IDs, 
        descriptions, steps, and expected results.
        """
        if not isinstance(test_cases, str) or not test_cases.strip():
            return 0
            
        # Look for key elements in well-structured test cases
        has_ids = bool(re.search(r'TC-\d+|Test Case \d+|Test ID', test_cases))
        has_descriptions = bool(re.search(r'Description:|Test Description:|Title:', test_cases))
        has_steps = bool(re.search(r'Steps:|Test Steps:|Procedure:', test_cases))
        has_expected = bool(re.search(r'Expected|Result|Outcome|Assertion', test_cases))
        
        # Calculate structure score
        structure_elements = [has_ids, has_descriptions, has_steps, has_expected]
        return sum(structure_elements) / len(structure_elements)
    
    def evaluate_requirement_coverage(test_cases, requirements):
        """
        Evaluate if the test cases cover the specified requirements.
        """
        if not isinstance(test_cases, str) or not test_cases.strip() or not isinstance(requirements, str) or not requirements.strip():
            return 0
            
        # Extract key requirement phrases
        key_phrases = []
        for line in requirements.split('\n'):
            # Look for requirement statements that typically start with phrases like:
            stripped = line.strip()
            if re.match(r'^(The system|Application|User|Software|Function|Feature|It|System|FR-\d+)', stripped):
                # Add the whole phrase or sentence
                key_phrases.append(stripped)
            # Or extract requirement numbers/IDs
            req_ids = re.findall(r'(REQ-\d+|FR-\d+|NFR-\d+)', stripped)
            key_phrases.extend(req_ids)
        
        # Remove duplicates and very short phrases
        key_phrases = [p for p in set(key_phrases) if len(p) > 5]
        
        if not key_phrases:
            return 0.5  # Default score if no key phrases found
        
        # Count how many requirement phrases are covered in test cases
        covered_count = 0
        test_cases_lower = test_cases.lower()
        
        for phrase in key_phrases:
            # Check if the phrase or a significant part of it appears in test cases
            if len(phrase) > 20:
                # For longer phrases, check if a significant portion is covered
                words = phrase.lower().split()
                significant_words = [w for w in words if len(w) > 3 and w not in ['system', 'shall', 'should', 'must', 'will', 'application', 'user', 'function']]
                if significant_words and any(word in test_cases_lower for word in significant_words):
                    covered_count += 1
            else:
                # For shorter phrases, check for exact match
                if phrase.lower() in test_cases_lower:
                    covered_count += 1
        
        # Calculate coverage score
        return covered_count / len(key_phrases) if key_phrases else 0.5
    
    def count_test_cases(test_cases):
        """Count the number of test cases in the output."""
        if not isinstance(test_cases, str) or not test_cases.strip():
            return 0
            
        # Look for patterns that indicate test case headers
        patterns = [
            r'Test Case \d+',
            r'TC-\d+',
            r'Test ID:?\s*\d+',
            r'Test \d+:',
            r'\d+\.\s+Test Case:'
        ]
        
        # Count matches for each pattern
        counts = []
        for pattern in patterns:
            matches = re.findall(pattern, test_cases)
            if matches:
                counts.append(len(matches))
        
        # Return the maximum count found (or 0 if none found)
        return max(counts) if counts else 0
    
    def has_edge_cases(test_cases):
        """Check if the test cases include edge cases or negative testing."""
        if not isinstance(test_cases, str) or not test_cases.strip():
            return 0
            
        # Look for terms that indicate edge or negative test cases
        edge_case_terms = [
            'edge case', 'boundary', 'negative', 'invalid', 'error', 
            'exception', 'fail', 'incorrect', 'empty', 'null', 'maximum', 
            'minimum', 'exceed', 'overflow', 'timeout', 'stress', 'load'
        ]
        
        test_cases_lower = test_cases.lower()
        
        # Check for presence of edge case terms
        edge_case_found = any(term in test_cases_lower for term in edge_case_terms)
        
        return 1 if edge_case_found else 0
    
    # Apply evaluations
    test_cases_df['structure_score'] = test_cases_df['test_cases'].apply(evaluate_test_cases_structure)
    test_cases_df['coverage_score'] = test_cases_df.apply(
        lambda row: evaluate_requirement_coverage(row['test_cases'], row['requirements']), 
        axis=1
    )
    test_cases_df['test_case_count'] = test_cases_df['test_cases'].apply(count_test_cases)
    test_cases_df['has_edge_cases'] = test_cases_df['test_cases'].apply(has_edge_cases)
    
    # Calculate composite quality score (weighted average)
    test_cases_df['score'] = (
        (test_cases_df['structure_score'] * 0.4) + 
        (test_cases_df['coverage_score'] * 0.4) + 
        (test_cases_df['has_edge_cases'] * 0.2)
    )
    
    # Create separate dataframes for each evaluation with the required 'score' column
    structure_df = test_cases_df[['structure_score']].rename(columns={'structure_score': 'score'})
    coverage_df = test_cases_df[['coverage_score']].rename(columns={'coverage_score': 'score'})
    edge_cases_df = test_cases_df[['has_edge_cases']].rename(columns={'has_edge_cases': 'score'})
    
    # Log the evaluations to Phoenix
    px.Client().log_evaluations(
        SpanEvaluations(eval_name="Test Case Structure Score", dataframe=structure_df),
    )
    
    px.Client().log_evaluations(
        SpanEvaluations(eval_name="Requirement Coverage Score", dataframe=coverage_df),
    )
    
    px.Client().log_evaluations(
        SpanEvaluations(eval_name="Edge Cases Inclusion", dataframe=edge_cases_df),
    )
    
    px.Client().log_evaluations(
        SpanEvaluations(eval_name="Test Case Overall Quality", dataframe=test_cases_df[['score']]),
    )
    
    print("Test Case Evaluation Summary:")
    print(f"Total test case generations evaluated: {len(test_cases_df)}")
    print(f"Average structure score: {test_cases_df['structure_score'].mean():.2f}")
    print(f"Average requirements coverage: {test_cases_df['coverage_score'].mean():.2f}")
    print(f"Percentage with edge cases: {test_cases_df['has_edge_cases'].mean()*100:.1f}%")
    print(f"Average test cases per request: {test_cases_df['test_case_count'].mean():.1f}")
    print(f"Overall quality score: {test_cases_df['score'].mean():.2f}")
else:
    print("No test case generation spans found in the project")