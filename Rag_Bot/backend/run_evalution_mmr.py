import json
import os
import sys
from unittest.mock import MagicMock

# --- Monkey-patch for Ragas compatibility with newer Langchain ---
sys.modules['langchain_community.chat_models'] = MagicMock()
sys.modules['langchain_community.chat_models.vertexai'] = MagicMock()
sys.modules['langchain_community.chat_models.vertexai'].ChatVertexAI = MagicMock()

from datasets import Dataset

# Project modules
from pdf_loader import load_pdf
from chunker import split_documents
from embeddings import get_embedding_model
from Rag_Bot.backend.Documents_Store import create_vector_store
from graph_builder_mmr import build_graph
from llm import get_llm

# Ragas imports
from ragas import evaluate
from ragas.metrics import (
    Faithfulness as RagasFaithfulness,
    AnswerRelevancy as RagasAnswerRelevancy,
    ContextPrecision as RagasContextPrecision,
    ContextRecall as RagasContextRecall
)

# DeepEval imports
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric as DeepEvalFaithfulness,
    AnswerRelevancyMetric as DeepEvalAnswerRelevancy,
    HallucinationMetric as DeepEvalHallucination
)
from deepeval.models.base_model import DeepEvalBaseLLM

# Custom DeepEval LLM Wrapper for Ollama
class CustomOllamaJudge(DeepEvalBaseLLM):
    def __init__(self):
        self.model = get_llm()

    def load_model(self):
        return self.model

    def generate(self, prompt: str) -> str:
        response = self.model.invoke(prompt)
        return response.content

    async def a_generate(self, prompt: str) -> str:
        response = await self.model.ainvoke(prompt)
        return response.content

    def get_model_name(self):
        return "Ollama gemma4:31b"


def run_evaluation():
    print("\n--- Initializing Pipeline ---")
    docs = load_pdf("sample.pdf")
    chunks = split_documents(docs)
    embeddings = get_embedding_model()
    vector_store = create_vector_store(chunks, embeddings)
    graph = build_graph()
    
    print("\n--- Loading Evaluation Dataset ---")
    with open("evaluation_dataset.json", "r") as f:
        eval_data = json.load(f)

    ragas_data = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": []
    }
    
    deepeval_test_cases = []

    print(f"\n--- Running {len(eval_data)} Questions through RAG Pipeline ---")
    
    for item in eval_data:
        question = item["question"]
        ground_truth = item["ground_truth"]
        
        print(f"Q: {question}")
        
        result = graph.invoke({
            "question": question,
            "chat_history": [],
            "vector_store": vector_store
        })
        
        answer = result["answer"]
        docs = result["docs"]
        contexts = [d.page_content for d in docs]
        
        # Populate Ragas dataset
        ragas_data["question"].append(question)
        ragas_data["answer"].append(answer)
        ragas_data["contexts"].append(contexts)
        ragas_data["ground_truth"].append(ground_truth)
        
        # Populate DeepEval test case
        test_case = LLMTestCase(
            input=question,
            actual_output=answer,
            expected_output=ground_truth,
            retrieval_context=contexts,
            context=contexts
        )
        deepeval_test_cases.append(test_case)

    print("\n===============================")
    print("      RAGAS EVALUATION         ")
    print("===============================")
    
    dataset = Dataset.from_dict(ragas_data)
    judge_llm = get_llm()
    
    ragas_result = evaluate(
        dataset,
        metrics=[
            RagasFaithfulness(),
            RagasAnswerRelevancy(),
            RagasContextPrecision(),
            RagasContextRecall()
        ],
        llm=judge_llm,
        embeddings=embeddings
    )
    print(ragas_result)

    print("\n===============================")
    print("     DEEPEVAL EVALUATION       ")
    print("===============================")
    
    custom_judge = CustomOllamaJudge()
    
    # Initialize metrics with our custom judge
    de_faithfulness = DeepEvalFaithfulness(model=custom_judge)
    de_relevancy = DeepEvalAnswerRelevancy(model=custom_judge)
    de_hallucination = DeepEvalHallucination(model=custom_judge)
    
    de_faithfulness_scores = []
    de_relevancy_scores = []
    de_hallucination_scores = []
    
    for i, test_case in enumerate(deepeval_test_cases):
        print(f"\nMeasuring Test Case {i+1} / {len(deepeval_test_cases)}...")
        
        de_faithfulness.measure(test_case)
        de_relevancy.measure(test_case)
        de_hallucination.measure(test_case)
        
        de_faithfulness_scores.append(de_faithfulness.score)
        de_relevancy_scores.append(de_relevancy.score)
        de_hallucination_scores.append(de_hallucination.score)
        
    avg_faithfulness = sum(de_faithfulness_scores) / len(de_faithfulness_scores)
    avg_relevancy = sum(de_relevancy_scores) / len(de_relevancy_scores)
    avg_hallucination = sum(de_hallucination_scores) / len(de_hallucination_scores)
    
    print("\nDeepEval Average Scores:")
    print(f"Faithfulness:      {avg_faithfulness:.2f}")
    print(f"Answer Relevancy:  {avg_relevancy:.2f}")
    print(f"Hallucination:     {avg_hallucination:.2f}")
    
    print("\nEvaluation Complete!")

if __name__ == "__main__":
    # Ensure warnings don't clutter the terminal
    import warnings
    warnings.filterwarnings("ignore")
    run_evaluation()