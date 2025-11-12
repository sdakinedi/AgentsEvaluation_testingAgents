import warnings
warnings.filterwarnings('ignore')

import phoenix as px
from phoenix.evals import OpenAIModel
from phoenix.experiments import run_experiment, evaluate_experiment
from phoenix.experiments.types import Example
from phoenix.experiments.evaluators import create_evaluator
from phoenix.otel import register
import pandas as pd
from datetime import datetime
from openinference.instrumentation.openai import OpenAIInstrumentor
import os
import nest_asyncio
nest_asyncio.apply()
from phoenix.trace import SpanEvaluations


PHOENIX_API_KEY = os.getenv("PHOENIX_API_KEY")
DIAL_API_KEY = os.getenv("DIAL_API_KEY")
PROJECT_NAME = os.getenv("PHOENIX_EVAL_PROJECT")

# Add Phoenix API Key for tracing
#PHOENIX_API_KEY = "692a40cd57ca8e0f86a:57e4727"
os.environ["PHOENIX_CLIENT_HEADERS"] = f"api_key={PHOENIX_API_KEY}"
os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = "https://app.phoenix.arize.com"

tracer_provider = register(
  project_name=PROJECT_NAME, 
  auto_instrument=True # Auto-instrument your app based on installed dependencies
)


OpenAIInstrumentor().instrument(tracer_provider = tracer_provider)

tracer = tracer_provider.get_tracer(__name__)

from main import *
from tools import *


feature = "Ride Booking from Source A to B"
data_requirements = "User ID, Source Location, Destination Location, Date and Time, Payment Method"
format = "JSON"
framework = "Selenium"
language = "Python"
additional_requirements  = "The code should be runnable in a python environment with Selenium installed."

convergence_questions = [
    f"What are the critical test cases for {feature}?",
    #f"How can I ensure maximum test coverage for {feature}?",
    f"What are the edge cases to consider for {feature}?",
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
    # f"How can I ensure {feature} is user-friendly across different devices?"
    #f"Can you write automation code to test the {feature} with the {framework} in the {language}?. Please follow the {additional_requirements}",
]

convergence_df = pd.DataFrame({
    'question': convergence_questions
})

now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
dataset = px.Client().upload_dataset(dataframe=convergence_df, 
                                   dataset_name=f"convergence_questions-{now}",
                                   input_keys=["question"])


## Define the experiment
# # helper method to format the output returned by the task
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

# # helper method to run the agent and track the path
def run_agent_and_track_path(example: Example) -> str:
    messages = [{"role": "user", "content": example.input.get("question")}]
    ret = run_agent(messages)
    #print(f"@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@ return from the agent is: : {ret}")
    return {"path_length": len(ret), "messages": format_message_steps(ret)}

# Run the experiment  
experiment = run_experiment(dataset,
                            run_agent_and_track_path,
                            experiment_name="Convergence Eval",
                            experiment_description="Evaluating the convergence of the agent")

experiment.as_dataframe()  

#print("###################################### Experiment is: #########################################################")
print(experiment.as_dataframe())
#print(print("############################# Experiment Finished: #########################################################"))


# Evaluate the experiment
outputs = experiment.as_dataframe()["output"].to_dict().values()

# Will include the user and system messages
optimal_path_length = min(output.get('path_length') for output in outputs if output and output.get('path_length') is not None)
print(f"The optimal path length is {optimal_path_length}")

@create_evaluator(name="Convergence Eval", kind="CODE")
def evaluate_path_length(output: str) -> float:
    if output and output.get("path_length"):
        return optimal_path_length/float(output.get("path_length"))
    else:
        return 0

experiment = evaluate_experiment(experiment,
                            evaluators=[evaluate_path_length])
