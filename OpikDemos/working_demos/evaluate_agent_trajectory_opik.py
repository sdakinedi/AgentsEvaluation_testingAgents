import warnings
warnings.filterwarnings('ignore')

import os
from opik import Opik
from opik.evaluation import evaluate
from opik.evaluation.metrics import base_metric, score_result
import pandas as pd
from datetime import datetime
import nest_asyncio
nest_asyncio.apply()

from main import *  # Import your Opik-traced agent
from tools import *

# Setup Opik client
project_name = "software-testing-agent"
os.environ["OPIK_API_KEY"] = "ORCUCsiPVrZuGcj3WRrk9NeAF"  # Your Opik API key

opik_client = Opik(project_name=project_name)

# Configuration
feature = "Ride Booking from Source A to B"
data_requirements = "User ID, Source Location, Destination Location, Date and Time, Payment Method"
format = "JSON"
framework = "Selenium"
language = "Python"
additional_requirements = "The code should be runnable in a python environment with Selenium installed."

# Define convergence questions for trajectory evaluation
convergence_questions = [
    f"What are the critical test cases for {feature}?",
    f"What are the edge cases to consider for {feature}?",
    # You can uncomment more questions as needed
    # f"How can I ensure maximum test coverage for {feature}?",
    # f"What types of testing should be performed for {feature}?",
    # f"What are common defects found in {feature}?",
    # f"How can I detect edge case failures in {feature}?",
    # f"What are the best strategies to debug a failing test case for {feature}?",
    # f"Can you generate an automated test script for {feature}?",
    # f"How should I structure test automation for {feature}?",
    # f"What tools are best suited to automate testing for {feature}?",
    # f"What are the key performance metrics to test for {feature}?",
    # f"How do I simulate high traffic conditions for {feature}?",
    # f"How can I identify memory leaks or crashes in {feature}?",
    # f"What are the potential security risks in {feature}?",
    # f"How can I test for vulnerabilities in {feature}?",
    # f"What compliance standards should be validated for {feature}?",
    # f"How can I test the usability of {feature}?",
    # f"What accessibility tests should I perform for {feature}?",
    # f"How can I ensure {feature} is user-friendly across different devices?",
    # f"Can you write automation code to test the {feature} with the {framework} in the {language}?. Please follow the {additional_requirements}",
]

# Create dataset
now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
dataset_name = f"convergence_questions-{now}"

# Prepare dataset items
dataset_items = [{"question": question} for question in convergence_questions]

# Create or get dataset
dataset = opik_client.get_or_create_dataset(name=dataset_name)
dataset.insert(dataset_items)

print(f"Created dataset '{dataset_name}' with {len(dataset_items)} questions")

# ----------------------------
# Helper Functions
# ----------------------------

def format_message_steps(messages):
    """
    Convert a list of message objects into a readable format that shows the steps taken.

    Args:
        messages (list): A list of message objects containing role, content, tool calls, etc.

    Returns:
        str: A readable string showing the steps taken.
    """
    steps = []
    for message in messages:
        role = message.get("role")
        if role == "user":
            steps.append(f"User: {message.get('content')}")
        elif role == "system":
            steps.append("System: Provided context")
        elif role == "assistant":
            if message.get("tool_calls"):
                for tool_call in message["tool_calls"]:
                    tool_name = tool_call["function"]["name"]
                    steps.append(f"Assistant: Called tool '{tool_name}'")
            else:
                steps.append(f"Assistant: {message.get('content')}")
        elif role == "tool":
            steps.append(f"Tool response: {message.get('content')}")
    
    return "\n".join(steps)

def run_agent_and_track_path(dataset_item):
    """
    Run the agent and track the conversation path length and steps.
    
    Args:
        dataset_item: Dictionary containing the question
    
    Returns:
        dict: Contains path_length, messages, and formatted steps
    """
    try:
        question = dataset_item.get("question", "")
        messages = [{"role": "user", "content": question}]
        
        # Run the agent
        ret = run_agent(messages)
        
        # Format the steps for readability
        formatted_steps = format_message_steps(ret)
        
        return {
            "path_length": len(ret),
            "messages": ret,
            "formatted_steps": formatted_steps,
            "success": True
        }
    except Exception as e:
        return {
            "path_length": float('inf'),  # Infinite path length for errors
            "messages": [],
            "formatted_steps": f"Error: {str(e)}",
            "success": False
        }

# ----------------------------
# Custom Convergence Metric
# ----------------------------

class ConvergenceMetric(base_metric.BaseMetric):
    def __init__(self, optimal_path_length: int, name: str = "convergence_efficiency"):
        self.name = name
        self.optimal_path_length = optimal_path_length

    def score(self, output, **kwargs):
        """
        Calculate convergence efficiency based on path length.
        Score = optimal_path_length / actual_path_length
        """
        try:
            if not output or not output.get("success", False):
                return score_result.ScoreResult(
                    name=self.name,
                    value=0.0,
                    reason="Agent execution failed"
                )
            
            actual_path_length = output.get("path_length", float('inf'))
            
            if actual_path_length == float('inf'):
                return score_result.ScoreResult(
                    name=self.name,
                    value=0.0,
                    reason="Infinite path length (execution error)"
                )
            
            if actual_path_length == 0:
                return score_result.ScoreResult(
                    name=self.name,
                    value=0.0,
                    reason="Zero path length (no conversation)"
                )
            
            # Calculate efficiency score
            efficiency_score = min(1.0, self.optimal_path_length / actual_path_length)
            
            return score_result.ScoreResult(
                name=self.name,
                value=efficiency_score,
                reason=f"Path efficiency: {self.optimal_path_length}/{actual_path_length} = {efficiency_score:.3f}"
            )
            
        except Exception as e:
            return score_result.ScoreResult(
                name=self.name,
                value=0.0,
                reason=f"Scoring error: {str(e)}"
            )

# ----------------------------
# Path Length Analysis Metric
# ----------------------------

class PathLengthAnalysis(base_metric.BaseMetric):
    def __init__(self, name: str = "path_length_analysis"):
        self.name = name

    def score(self, output, **kwargs):
        """
        Analyze the path length and provide detailed feedback.
        """
        try:
            if not output or not output.get("success", False):
                return score_result.ScoreResult(
                    name=self.name,
                    value=0.0,
                    reason="Agent execution failed"
                )
            
            path_length = output.get("path_length", 0)
            
            # Categorize path length
            if path_length <= 3:
                category = "Optimal"
                value = 1.0
            elif path_length <= 5:
                category = "Good"
                value = 0.8
            elif path_length <= 8:
                category = "Acceptable"
                value = 0.6
            elif path_length <= 12:
                category = "Suboptimal"
                value = 0.4
            else:
                category = "Poor"
                value = 0.2
            
            return score_result.ScoreResult(
                name=self.name,
                value=value,
                reason=f"Path length: {path_length} messages ({category})"
            )
            
        except Exception as e:
            return score_result.ScoreResult(
                name=self.name,
                value=0.0,
                reason=f"Analysis error: {str(e)}"
            )

# ----------------------------
# Evaluation Task
# ----------------------------

def trajectory_evaluation_task(dataset_item):
    """
    Evaluation task that runs the agent and tracks trajectory metrics.
    """
    try:
        question = dataset_item.get("question", "")
        
        # Run agent and track path
        result = run_agent_and_track_path(dataset_item)
        
        return {
            "input": question,
            "output": result,
            "metadata": {
                "question": question,
                "path_length": result.get("path_length", 0),
                "success": result.get("success", False)
            }
        }
        
    except Exception as e:
        return {
            "input": dataset_item.get("question", ""),
            "output": {
                "path_length": float('inf'),
                "messages": [],
                "formatted_steps": f"Error: {str(e)}",
                "success": False
            },
            "metadata": {
                "question": dataset_item.get("question", ""),
                "path_length": float('inf'),
                "success": False,
                "error": str(e)
            }
        }

# ----------------------------
# Run Initial Evaluation to Find Optimal Path
# ----------------------------

print("Running initial evaluation to determine optimal path length...")

# Run evaluation to collect all path lengths
initial_results = []
for item in dataset_items:
    result = trajectory_evaluation_task(item)
    initial_results.append(result)

# Calculate optimal path length
successful_results = [r for r in initial_results if r["output"].get("success", False)]
if successful_results:
    path_lengths = [r["output"]["path_length"] for r in successful_results]
    optimal_path_length = min(path_lengths)
    average_path_length = sum(path_lengths) / len(path_lengths)
    
    print(f"Optimal path length: {optimal_path_length}")
    print(f"Average path length: {average_path_length:.2f}")
    print(f"Path length range: {min(path_lengths)} - {max(path_lengths)}")
else:
    print("No successful executions found, using default optimal path length of 3")
    optimal_path_length = 3

# ----------------------------
# Run Full Evaluation with Metrics
# ----------------------------

print(f"\nRunning full trajectory evaluation with optimal path length: {optimal_path_length}")

# Define metrics
metrics = [
    ConvergenceMetric(optimal_path_length=optimal_path_length),
    PathLengthAnalysis()
]

# Run evaluation
eval_results = evaluate(
    experiment_name=f"Trajectory_Convergence_Eval_{now}",
    dataset=dataset,
    task=trajectory_evaluation_task,
    scoring_metrics=metrics
)

print("\nTrajectory evaluation completed!")
print(f"Results logged to Opik project: {project_name}")

# ----------------------------
# Display Results Summary
# ----------------------------

try:
    # Create summary of results
    summary_data = []
    for result in initial_results:
        output = result["output"]
        summary_data.append({
            "Question": result["input"][:100] + "..." if len(result["input"]) > 100 else result["input"],
            "Path_Length": output.get("path_length", "N/A"),
            "Success": output.get("success", False),
            "Efficiency": f"{optimal_path_length}/{output.get('path_length', 'N/A')}" if output.get("success") else "N/A"
        })
    
    summary_df = pd.DataFrame(summary_data)
    print("\n" + "="*80)
    print("TRAJECTORY EVALUATION SUMMARY")
    print("="*80)
    print(summary_df.to_string(index=False))
    print("="*80)
    
    # Calculate overall metrics
    successful_count = len([r for r in initial_results if r["output"].get("success", False)])
    total_count = len(initial_results)
    success_rate = successful_count / total_count if total_count > 0 else 0
    
    print(f"\nOverall Metrics:")
    print(f"Success Rate: {success_rate:.2%} ({successful_count}/{total_count})")
    print(f"Optimal Path Length: {optimal_path_length}")
    print(f"Average Path Length: {average_path_length:.2f}" if successful_results else "N/A")
    
except Exception as e:
    print(f"Error generating summary: {e}")

print(f"\nEvaluation complete! Check your Opik dashboard for detailed results.")