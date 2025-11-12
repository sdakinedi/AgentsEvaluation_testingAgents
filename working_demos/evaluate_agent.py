import warnings
warnings.filterwarnings('ignore')

import json
import phoenix as px
import os
from phoenix.otel import register
from openinference.instrumentation.openai import OpenAIInstrumentor
from openinference.semconv.trace import SpanAttributes
from opentelemetry.trace import Status, StatusCode
from openinference.instrumentation import Tr]acerProvider
from tqdm import tqdm
from phoenix.evals import (
    TOOL_CALLING_PROMPT_TEMPLATE, 
    llm_classify,
    OpenAIModel
)
from phoenix.trace import SpanEvaluations
from phoenix.trace.dsl import SpanQuery
from openinference.instrumentation import suppress_tracing

import nest_asyncio
nest_asyncio.apply()

PHOENIX_API_KEY = os.getenv("PHOENIX_API_KEY")
DIAL_API_KEY = os.getenv("DIAL_API_KEY")
PHOENIX_EVAL_PROJECT = os.getenv("PHOENIX_EVAL_PROJECT")

# Phoenix API Key for tracing
#PHOENIX_API_KEY = "692a40cd57ca8e0f86a:57e4727"
os.environ["PHOENIX_CLIENT_HEADERS"] = f"api_key={PHOENIX_API_KEY}"
os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = "https://app.phoenix.arize.com"

tracer_provider = register(
  project_name=PHOENIX_EVAL_PROJECT, # Default is 'default'
  auto_instrument=True # Auto-instrument your app based on installed dependencies
)

OpenAIInstrumentor().instrument(tracer_provider = tracer_provider)

tracer = tracer_provider.get_tracer(__name__)

from tools import *
from main import *


feature = "Ride Booking from Source A to B"
data_requirements = "User ID, Source Location, Destination Location, Date and Time, Payment Method"
format = "JSON"
framework = "Selenium"
language = "Python"
additional_requirements  = "The code should be runnable in a python environment with Selenium installed."
requirements = f"Include the following details for each test case: TC_ID, Requirement ID, TC_Description, Precondition, Steps, Expected Result."
context = f"Uber App. Uber is a ride booking application"


#add questions to ask the agent
# Define testing-specific questions
agent_questions = [
    f"Can you write test cases  for {feature}? Requirements: {requirements}. Context: {context}."
    # f"What are the critical test cases for {feature}?",
    # f"How can I ensure maximum test coverage for {feature}?",
    #f"What are the edge cases to consider for {feature}?",
    # f"What types of testing should be performed for {feature}?",
    f"What are common defects found in {feature}?",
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
    # f"Can you prepare the test data to test the {feature} with the {data_requirements} in the {format} format?",
    # f"Can you write automation code to test the {feature} with the {framework} in the {language}?. Please follow the {additional_requirements}",
]


for question in tqdm(agent_questions, desc="Processing questions"):
    try:
        ret = start_main_span([{"role": "user", "content": question}])
    except Exception as e:
        print(f"Error processing question: {question}")
        print(e)
        continue

print(TOOL_CALLING_PROMPT_TEMPLATE)


#########################
######### Querying the Required Spans from Phenoix
######## This is needed to label the spans as LLM or not and then use them to evaluate the agent
#########################

from openai import AzureOpenAI


MODEL_eval = OpenAIModel(
    api_key=api_key,
    azure_endpoint="https://ai-proxy.lab.epam.com",
    api_version = "2024-02-01",
    azure_deployment="gpt-4o",
)

query = SpanQuery().where(
    # Filter for the `LLM` span kind.
    # The filter condition is a string of valid Python boolean expression.
    "span_kind == 'LLM'",
).select(
    question="input.value",
    tool_call="llm.tools"
)

# The Phoenix Client can take this query and return the dataframe.
tool_calls_df = px.Client().query_spans(query, 
                                        project_name=PROJECT_NAME, 
                                        timeout=None)
tool_calls_df = tool_calls_df.dropna(subset=["tool_call"])

tool_calls_df.head()


#########################
######### Evaluating Tool Calling capability of the router agent
######## This is needed to evaluate the agent
#########################
with suppress_tracing():
    tool_call_eval = llm_classify(
        dataframe = tool_calls_df,
        template = TOOL_CALLING_PROMPT_TEMPLATE.template[0].template.replace("{tool_definitions}", 
                                                                 json.dumps(tools).replace("{", '"').replace("}", '"')),
        rails = ['correct', 'incorrect'],
        #model=OpenAIModel(model="gpt-4o"),
        model=MODEL_eval,
        provide_explanation=True
    )

tool_call_eval['score'] = tool_call_eval.apply(lambda x: 1 if x['label']=='correct' else 0, axis=1)

tool_call_eval.head()

px.Client().log_evaluations(
    SpanEvaluations(eval_name="Tool Calling Eval", dataframe=tool_call_eval),
)