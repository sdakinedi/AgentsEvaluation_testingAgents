import os
from opik import Opik
from opik.evaluation import evaluate
from opik.evaluation.metrics import base_metric, score_result
import pandas as pd
from datetime import datetime, timedelta
from main import *
from tools import *

# Setup Opik client
opik_client = Opik(project_name="software-testing-agent")

# ==================================================
# APPROACH 1: DATASET-BASED EVALUATION
# ==================================================

def dataset_based_evaluation():
    """
    Systematic evaluation using curated test cases
    Purpose: Ensure consistent performance on known scenarios
    """
    print("=== Dataset-Based Evaluation ===")
    
    # Create controlled test dataset
    test_scenarios = [
        {
            "input": "Write test cases for user login functionality",
            "expected_tool": "generate_test_cases",
            "category": "test_generation"
        },
        {
            "input": "Create automation code for payment testing using Selenium",
            "expected_tool": "write_test_automation", 
            "category": "automation"
        },
        {
            "input": "Generate test data for user registration in JSON format",
            "expected_tool": "create_test_data",
            "category": "data_generation"
        }
    ]
    
    # Create dataset
    dataset = opik_client.get_or_create_dataset(name="controlled_test_scenarios")
    dataset.insert(test_scenarios)
    
    # Custom metric for dataset evaluation
    class ToolSelectionAccuracy(base_metric.BaseMetric):
        def __init__(self):
            self.name = "tool_selection_accuracy"
        
        def score(self, output, expected_tool, **kwargs):
            actual_tools = output.get("tools_called", [])
            if expected_tool in actual_tools:
                return score_result.ScoreResult(
                    name=self.name,
                    value=1.0,
                    reason=f"Correctly selected {expected_tool}"
                )
            return score_result.ScoreResult(
                name=self.name,
                value=0.0,
                reason=f"Expected {expected_tool}, got {actual_tools}"
            )
    
    def evaluation_task(dataset_item):
        # Run your agent here
        result = run_agent([{"role": "user", "content": dataset_item["input"]}])
        
        # Extract tools called
        tools_called = extract_tools_from_result(result)
        
        return {
            "input": dataset_item["input"],
            "output": {"tools_called": tools_called},
            "expected_tool": dataset_item["expected_tool"]
        }
    
    # Run dataset evaluation
    eval_results = evaluate(
        experiment_name="Controlled_Scenarios_Eval",
        dataset=dataset,
        task=evaluation_task,
        scoring_metrics=[ToolSelectionAccuracy()]
    )
    
    print("Dataset evaluation completed!")
    return eval_results

# ==================================================
# APPROACH 2: TRACE-BASED EVALUATION  
# ==================================================

def trace_based_evaluation():
    """
    Analyze actual agent usage from production traces
    Purpose: Understand real-world performance and user patterns
    """
    print("\n=== Trace-Based Evaluation ===")
    
    # Get traces from the last 24 hours
    end_time = datetime.now()
    start_time = end_time - timedelta(days=1)
    
    try:
        # Fetch actual traces (this API may vary based on Opik version)
        traces = opik_client.search_traces(
            project_name="software-testing-agent",
            max_results=100000
        )

        
        print(f"Found {len(traces)} traces to analyze")
        
        # Analyze trace patterns
        analysis_results = analyze_production_traces(traces)
        
        return analysis_results
        
    except Exception as e:
        print(f"Error fetching traces: {e}")
        return create_mock_trace_analysis()

def analyze_production_traces(traces):
    """Analyze real traces for patterns and issues"""
    
    analysis = {
        "total_conversations": len(traces),
        "tool_usage_patterns": {},
        "error_rate": 0,
        "avg_conversation_length": 0,
        "common_failure_points": []
    }
    
    conversation_lengths = []
    tool_calls = []
    errors = 0
    
    for trace in traces:
        try:
            # Analyze each trace
            spans = getattr(trace, 'spans', [])
            conversation_length = len(spans)
            conversation_lengths.append(conversation_length)
            
            # Extract tool usage
            for span in spans:
                if hasattr(span, 'name') and 'tool' in span.name.lower():
                    tool_calls.append(span.name)
                
                # Check for errors
                if hasattr(span, 'status') and 'error' in str(span.status).lower():
                    errors += 1
                    analysis["common_failure_points"].append(span.name)
        
        except Exception as e:
            errors += 1
            analysis["common_failure_points"].append(f"Trace analysis error: {str(e)}")
    
    # Calculate metrics
    analysis["error_rate"] = errors / len(traces) if traces else 0
    analysis["avg_conversation_length"] = sum(conversation_lengths) / len(conversation_lengths) if conversation_lengths else 0
    
    # Tool usage frequency
    from collections import Counter
    analysis["tool_usage_patterns"] = dict(Counter(tool_calls))
    
    return analysis

def create_mock_trace_analysis():
    """Create mock analysis when traces aren't available"""
    return {
        "total_conversations": 0,
        "tool_usage_patterns": {},
        "error_rate": 0,
        "avg_conversation_length": 0,
        "common_failure_points": [],
        "note": "No traces available - using mock data"
    }

# ==================================================
# APPROACH 3: HYBRID EVALUATION
# ==================================================

def hybrid_evaluation():
    """
    Combine dataset testing with trace analysis
    Purpose: Get both controlled validation and real-world insights
    """
    print("\n=== Hybrid Evaluation ===")
    
    # Run dataset evaluation
    dataset_results = dataset_based_evaluation()
    
    # Analyze production traces  
    trace_analysis = trace_based_evaluation()
    
    # Create comprehensive report
    hybrid_report = {
        "controlled_testing": {
            "accuracy": "Extract from dataset_results",
            "tool_selection": "Systematic validation"
        },
        "production_analysis": trace_analysis,
        "recommendations": generate_recommendations(dataset_results, trace_analysis)
    }
    
    print("\n=== Hybrid Evaluation Report ===")
    print(f"Production Conversations: {trace_analysis['total_conversations']}")
    print(f"Error Rate: {trace_analysis['error_rate']:.2%}")
    print(f"Avg Conversation Length: {trace_analysis['avg_conversation_length']:.1f}")
    print(f"Tool Usage: {trace_analysis['tool_usage_patterns']}")
    
    return hybrid_report

def generate_recommendations(dataset_results, trace_analysis):
    """Generate actionable recommendations"""
    recommendations = []
    
    if trace_analysis['error_rate'] > 0.1:
        recommendations.append("High error rate detected - review error handling")
    
    if trace_analysis['avg_conversation_length'] > 8:
        recommendations.append("Long conversations detected - optimize tool selection")
    
    if not trace_analysis['tool_usage_patterns']:
        recommendations.append("No tool usage detected - verify agent integration")
    
    return recommendations

# ==================================================
# UTILITY FUNCTIONS
# ==================================================

def extract_tools_from_result(result):
    """Extract tool calls from agent result"""
    tools_called = []
    for message in result:
        if message.get("role") == "assistant" and "tool_calls" in message:
            for tool_call in message["tool_calls"]:
                tools_called.append(tool_call["function"]["name"])
    return tools_called

def run_agent(messages):
    """Placeholder for your actual agent function"""
    # This should call your actual agent
    return start_main_span(messages)
    # return [
    #     {"role": "user", "content": messages[0]["content"]},
    #     {"role": "assistant", "content": "Mock response", "tool_calls": [
    #         {"function": {"name": "generate_test_cases"}}
    #     ]}
    # ]

# ==================================================
# MAIN EXECUTION
# ==================================================

if __name__ == "__main__":
    
    # Choose your evaluation approach:
    
    # 1. Controlled testing with curated scenarios
    # dataset_results = dataset_based_evaluation()
    
    # 2. Analysis of real production usage  
     trace_results = trace_based_evaluation()

     print("########## trace_results is: ##############",trace_results)
    
    # 3. Combined approach (recommended)
    #hybrid_results = hybrid_evaluation()