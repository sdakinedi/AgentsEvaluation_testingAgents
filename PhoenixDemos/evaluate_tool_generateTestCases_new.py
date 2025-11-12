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
from phoenix.evals import (
    TOOL_CALLING_PROMPT_TEMPLATE, 
    llm_classify,
    OpenAIModel
)
from phoenix.trace import SpanEvaluations
from phoenix.trace.dsl import SpanQuery
from openinference.instrumentation import suppress_tracing
import pandas as pd
from typing import Any, Dict, List, Optional
import ast
import asyncio

import nest_asyncio
nest_asyncio.apply()

PROJECT_NAME = "software-testing-agent"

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

# Define LLM evaluation prompt for test case quality
TEST_CASE_QUALITY_PROMPT = """
You are an expert in software testing and quality assurance. Your task is to evaluate the quality of test cases generated for a software feature based on the provided requirements.

Feature description: {feature}

Requirements: {requirements}

Generated test cases:
{test_cases}

Please evaluate these test cases on the following criteria:
1. Completeness: Do the test cases adequately cover all requirements?
2. Structure: Are the test cases well-structured with clear IDs, descriptions, steps, and expected results?
3. Edge Cases: Do the test cases include boundary conditions, invalid inputs, and error scenarios?
4. Clarity: Are the test steps clear, specific, and actionable?
5. Testability: Can these test cases be easily executed by a QA engineer?

After analyzing all criteria, categorize the overall quality into one of these classes:
- "Excellent": Test cases are exceptional across all evaluation criteria
- "Good": Test cases are solid but have minor deficiencies in one or two areas
- "Average": Test cases are acceptable but could use improvements in several areas
- "Poor": Test cases have significant issues and would need substantial rework

Class: 
"""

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
    # Prepare data for LLM evaluation
    eval_data = []
    for _, row in test_cases_df.iterrows():
        eval_data.append({
            "feature": row["feature"],
            "requirements": row["requirements"],
            "test_cases": row["test_cases"]
        })
    
    # Define scoring function for classification results
    def map_quality_to_score(classification: str) -> float:
        """Map quality classification to numeric score."""
        score_map = {
            "Excellent": 1.0,
            "Good": 0.75,
            "Average": 0.5,
            "Poor": 0.25
        }
        return score_map.get(classification, 0.5)

    model = OpenAIModel(
        api_key=api_key,
        azure_endpoint="https://ai-proxy.lab.epam.com",
        api_version = "2024-02-01",
        azure_deployment="gpt-4o",
    )
    
    # Run LLM classification (this will take some time depending on data size)
    print(f"Evaluating {len(eval_data)} test case generations with LLM...")
    
    # Run LLM evaluation in batches if needed
    async def run_llm_evaluations():
        results = []
        batch_size = 5  # Adjust based on your rate limits
        for i in range(0, len(eval_data), batch_size):
            batch = eval_data[i:i+batch_size]
            print(f"Processing batch {i//batch_size + 1} of {(len(eval_data)-1)//batch_size + 1}")
            
            batch_results = llm_classify(
                    template=TEST_CASE_QUALITY_PROMPT,
                    model=model,
                    rails=["Excellent", "Good", "Average", "Poor"],
                    data=batch
                ) 
            
            
            results.extend(batch_results)
            
        return results
    
    # Run evaluations
    eval_results = asyncio.run(run_llm_evaluations())
    

    print(f"LLM evaluation completed. Processed {len(eval_results)} test case generations.")
    print("############ results ############")
    print(eval_results)
    print("############ results ############")
    
    

    # Process results
    classifications = []
    scores = []
    explanations = []
    
    for result in eval_results:
        classification = result.get("classification", "Average")
        explanation = result.get("explanation", "")
        score = map_quality_to_score(classification)
        
        classifications.append(classification)
        scores.append(score)
        explanations.append(explanation)
    
    # Add results to dataframe
    test_cases_df["label"] = classifications
    test_cases_df["score"] = scores
    test_cases_df["explanation"] = explanations
    
    # Create detailed evaluation results with all criteria
    def extract_criteria_scores(explanation):
        """Extract individual criteria scores from LLM explanation if available."""
        criteria = {
            "completeness": 0.5,
            "structure": 0.5,
            "edge_cases": 0.5,
            "clarity": 0.5,
            "testability": 0.5
        }
        
        # Try to find scores in the explanation
        for criterion in criteria.keys():
            patterns = [
                f"{criterion}:?\\s*(\\d+)/\\s*10",  # Format: "Completeness: 8/10"
                f"{criterion}:?\\s*(\\d+)\\s*/\\s*10",
                f"{criterion}\\s+score:?\\s*(\\d+)"  # Format: "Completeness score: 8"
            ]
            
            import re
            for pattern in patterns:
                match = re.search(pattern, explanation, re.IGNORECASE)
                if match:
                    score_value = int(match.group(1))
                    criteria[criterion] = score_value / 10.0
                    break
                    
        return criteria
    
    # Try to extract detailed criteria scores where available
    detailed_scores = [extract_criteria_scores(exp) for exp in explanations]
    
    for criterion in ["completeness", "structure", "edge_cases", "clarity", "testability"]:
        test_cases_df[criterion] = [scores[criterion] for scores in detailed_scores]
    
    # Log the main evaluation to Phoenix
    px.Client().log_evaluations(
        SpanEvaluations(eval_name="Test Case Quality Evaluation", dataframe=test_cases_df[["score", "label", "explanation"]]),
    )
    
    # Print summary
    print("\nTest Case LLM Evaluation Summary:")
    print(f"Total test case generations evaluated: {len(test_cases_df)}")
    print(f"Quality classification distribution:")
    for classification, count in test_cases_df["label"].value_counts().items():
        print(f"  - {classification}: {count} ({count/len(test_cases_df)*100:.1f}%)")
    print(f"Average quality score: {test_cases_df['score'].mean():.2f}")
    
    # Save detailed results to CSV for further analysis
    test_cases_df.to_csv("test_case_llm_evaluation_results.csv", index=False)
    print("\nDetailed results saved to 'test_case_llm_evaluation_results.csv'")
else:
    print("No test case generation spans found in the project")