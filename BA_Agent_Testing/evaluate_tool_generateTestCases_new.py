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

PROJECT_NAME = os.getenv("PHOENIX_EVAL_PROJECT")
PHOENIX_API_KEY = os.getenv("PHOENIX_API_KEY")
DIAL_API_KEY = os.getenv("DIAL_API_KEY")

# Set Phoenix API headers
os.environ["PHOENIX_CLIENT_HEADERS"] = f"api_key={PHOENIX_API_KEY}"
os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = "https://app.phoenix.arize.com"

# Register tracing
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

# Span query for test case generations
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
    # --- Evaluation Functions ---

    def evaluate_test_cases_structure(test_cases):
        """
        Evaluate if the test cases follow structure with Test Case ID, 
        Description, Preconditions, Steps, Expected Results.
        """
        if not isinstance(test_cases, str) or not test_cases.strip():
            return 0
            
        has_test_case_id = bool(re.search(r'Test Case ID:\s*\d+', test_cases, re.IGNORECASE))
        has_description = bool(re.search(r'Description:', test_cases, re.IGNORECASE))
        has_preconditions = bool(re.search(r'Preconditions:', test_cases, re.IGNORECASE))
        has_steps = bool(re.search(r'Steps:', test_cases, re.IGNORECASE))
        has_numbered_steps = bool(re.search(r'^\s*\d+\.\s+', test_cases, re.MULTILINE))
        has_expected_results = bool(re.search(r'Expected Results:', test_cases, re.IGNORECASE))

        required_elements = [
            has_test_case_id,
            has_description,
            has_preconditions,
            has_steps,
            has_numbered_steps,
            has_expected_results
        ]
        
        return 1 if all(required_elements) else 0

    def evaluate_requirement_coverage(test_cases, requirements):
        """Evaluate if the test cases cover the specified requirements."""
        if not isinstance(test_cases, str) or not test_cases.strip() or not isinstance(requirements, str) or not requirements.strip():
            return 0
            
        key_phrases = []
        for line in requirements.split('\n'):
            stripped = line.strip()
            if re.match(r'^(The system|Application|User|Software|Function|Feature|It|System|FR-\d+)', stripped):
                key_phrases.append(stripped)
            req_ids = re.findall(r'(REQ-\d+|FR-\d+|NFR-\d+)', stripped)
            key_phrases.extend(req_ids)
        
        key_phrases = [p for p in set(key_phrases) if len(p) > 5]
        if not key_phrases:
            return 0.5
        
        covered_count = 0
        test_cases_lower = test_cases.lower()
        for phrase in key_phrases:
            if len(phrase) > 20:
                words = phrase.lower().split()
                significant_words = [w for w in words if len(w) > 3 and w not in ['system', 'shall', 'should', 'must', 'will', 'application', 'user', 'function']]
                if significant_words and any(word in test_cases_lower for word in significant_words):
                    covered_count += 1
            else:
                if phrase.lower() in test_cases_lower:
                    covered_count += 1
        
        return covered_count / len(key_phrases) if key_phrases else 0.5

    def count_test_cases(test_cases):
        """Count test cases using 'Test Case ID:' occurrences."""
        if not isinstance(test_cases, str) or not test_cases.strip():
            return 0
        matches = re.findall(r'Test Case ID:\s*\d+', test_cases)
        return len(matches)

    def has_edge_cases(test_cases):
        """Check if test cases include edge/negative scenarios."""
        if not isinstance(test_cases, str) or not test_cases.strip():
            return 0
        edge_case_terms = [
            'edge case', 'boundary', 'negative', 'invalid', 'error', 
            'exception', 'fail', 'incorrect', 'empty', 'null', 'maximum', 
            'minimum', 'exceed', 'overflow', 'timeout', 'stress', 'load'
        ]
        test_cases_lower = test_cases.lower()
        return 1 if any(term in test_cases_lower for term in edge_case_terms) else 0

    # --- Apply Evaluations ---

    test_cases_df['structure_score'] = test_cases_df['test_cases'].apply(evaluate_test_cases_structure)
    test_cases_df['coverage_score'] = test_cases_df.apply(
        lambda row: evaluate_requirement_coverage(row['test_cases'], row['requirements']), 
        axis=1
    )
    test_cases_df['test_case_count'] = test_cases_df['test_cases'].apply(count_test_cases)
    test_cases_df['has_edge_cases'] = test_cases_df['test_cases'].apply(has_edge_cases)

    # Final quality score (weighted)
    test_cases_df['score'] = (
        (test_cases_df['structure_score'] * 0.4) + 
        (test_cases_df['coverage_score'] * 0.4) + 
        (test_cases_df['has_edge_cases'] * 0.2)
    )

    # Log evaluations to Phoenix
    px.Client().log_evaluations(
        SpanEvaluations(eval_name="Test Case Structure Score", dataframe=test_cases_df[['structure_score']].rename(columns={'structure_score': 'score'})),
    )
    px.Client().log_evaluations(
        SpanEvaluations(eval_name="Requirement Coverage Score", dataframe=test_cases_df[['coverage_score']].rename(columns={'coverage_score': 'score'})),
    )
    px.Client().log_evaluations(
        SpanEvaluations(eval_name="Edge Cases Inclusion", dataframe=test_cases_df[['has_edge_cases']].rename(columns={'has_edge_cases': 'score'})),
    )
    px.Client().log_evaluations(
        SpanEvaluations(eval_name="Test Case Overall Quality", dataframe=test_cases_df[['score']]),
    )

    # Print evaluation summary
    print("Test Case Evaluation Summary:")
    print(f"Total test case generations evaluated: {len(test_cases_df)}")
    print(f"Average structure score: {test_cases_df['structure_score'].mean():.2f}")
    print(f"Average requirements coverage: {test_cases_df['coverage_score'].mean():.2f}")
    print(f"Percentage with edge cases: {test_cases_df['has_edge_cases'].mean()*100:.1f}%")
    print(f"Average test cases per request: {test_cases_df['test_case_count'].mean():.1f}")
    print(f"Overall quality score: {test_cases_df['score'].mean():.2f}")
else:
    print("No test case generation spans found in the project")
