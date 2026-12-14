import os
from dotenv import load_dotenv
from google import genai
from langchain_google_genai import ChatGoogleGenerativeAI
from rag import create_vector_store, retrieve_documents
from evaluation_dataset import EVALUATION_CASES

from ragas import EvaluationDataset, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextRecall,
    FactualCorrectness
)

load_dotenv()

GEMINI_API = os.getenv("GEMINI_API")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Create a Gemini client
client = genai.Client(api_key=GEMINI_API)

# Gemini model used by Ragas as the evaluator
judge_model = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=GEMINI_API
)

evaluator_llm = LangchainLLMWrapper(judge_model)

# Load the knowledge base
vector_store = create_vector_store()

evalution_data = []

for case in EVALUATION_CASES:
    question = case["question"]

    # Retrieve relevant documents
    documents = retrieve_documents(question, vector_store)
    contexts = [doc.page_content for doc in documents]
    context = "\n\n".join(contexts)

    prompt = f"""
    You are ShopSmart's customer support assistant.

    Answer using only the following context:
    {context}

    Customer question:
    {question}

    If the answer is unavailable in the context,
    clearly say so.
    """

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    evalution_data.append(
        {
            "user_input": question,
            "retrieved_contexts": contexts,
            "response": response.text,
            "reference": case["reference"]
        }
    )

# Convert data into Ragas evaluation dataset
dataset = EvaluationDataset.from_list(evalution_data)

# Run evaluation
result = evaluate(
    dataset=dataset,
    metrics=[
        Faithfulness(),
        LLMContextRecall(),
        FactualCorrectness()
    ],
    llm=evaluator_llm
)


print("=====RAG Evaluation Results=====")
print(result)