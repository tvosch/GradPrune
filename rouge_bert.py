import argparse
import json
from typing import List

from datasets import load_dataset
# Import registration tools
from swift.llm import (
    InferEngine, InferRequest, PtEngine, VllmEngine, 
    RequestConfig, register_dataset, 
    DatasetMeta
)
from swift.plugin import InferStats
from bert_score import score as bert_score
from rouge_score import rouge_scorer
from sklearn.metrics import accuracy_score


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Dutch Alpaca model with SWIFT framework")
    parser.add_argument("--model", type=str, required=True, help="Path to model")
    # Changed default to the ID you are using
    parser.add_argument("--dataset", type=str, default="BramVanroy/alpaca-cleaned-dutch", help="HF Dataset ID")
    parser.add_argument("--split", type=str, default="test_sft", help="Dataset split to use")
    parser.add_argument("--model_type", type=str, default="llama3_1", help="Model type identifier")
    parser.add_argument("--backend", type=str, default="pt", choices=["pt", "vllm"], help="Inference backend")
    parser.add_argument("--max_tokens", type=int, default=256, help="Maximum tokens to generate")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for PtEngine")
    parser.add_argument("--bertscore_model", type=str, default="GroNLP/bert-base-dutch-cased", help="BERTScore model")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.95, help="GPU memory utilization for vLLM")
    parser.add_argument("--tensor_parallel_size", type=int, default=1, help="Tensor parallel size for vLLM")
    return parser.parse_args()


def extract_user_assistant_from_messages(messages):
    """Extract user prompt and assistant response from messages format"""
    user = next(m["content"] for m in messages if m["role"] == "user")
    assistant = next(m["content"] for m in messages if m["role"] == "assistant")
    return user.strip(), assistant.strip()


def infer_batch(engine: InferEngine, infer_requests: List[InferRequest], max_tokens: int):
    """Run inference on batch of requests"""
    request_config = RequestConfig(max_tokens=max_tokens, temperature=0)
    metric = InferStats()
    resp_list = engine.infer(infer_requests, request_config, metrics=[metric])
    results = []
    for response in resp_list:
        results.append(response.choices[0].message.content)
    return results


def main():
    args = parse_args()
    
    print(f"Loading {args.dataset} split '{args.split}' directly from Hugging Face...")
    
    # This specifically gets 'test_sft' from the hub
    raw_dataset = load_dataset(args.dataset, split=args.split)
    
    # Convert to a list so it's compatible with the rest of your script
    dataset = list(raw_dataset)
    
    print(f'Dataset loaded: {len(dataset)} examples')
    
    # Extract labels (reference answers)
    label_list = []
    for element in dataset:
        _, assistant = extract_user_assistant_from_messages(element['messages'])
        label_list.append(assistant)
    
    # Initialize engine
    if args.backend == 'pt':
        engine = PtEngine(args.model, model_type=args.model_type, max_batch_size=args.batch_size)
    elif args.backend == 'vllm':
        engine = VllmEngine(
            args.model, 
            use_hf=True,
            model_type=args.model_type, 
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=args.tensor_parallel_size
        )
    
    # Run inference
    print("Running inference...")
    infer_requests = [InferRequest(messages=data['messages']) for data in dataset]
    predictions = infer_batch(engine, infer_requests, args.max_tokens)
    
    # Verify length match
    if len(predictions) != len(label_list):
        print(f"ERROR: Predictions ({len(predictions)}) != Labels ({len(label_list)})")
        return
    
    # Calculate exact match accuracy
    accuracy = accuracy_score(label_list, predictions)
    
    # Calculate ROUGE scores
    print("Calculating ROUGE scores...")
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    rouge_scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}
    
    for ref, pred in zip(label_list, predictions):
        scores = scorer.score(ref, pred)
        for key in ['rouge1', 'rouge2', 'rougeL']:
            rouge_scores[key].append(scores[key].fmeasure)
    
    avg_rouge = {key: sum(scores) / len(scores) for key, scores in rouge_scores.items()}
    
    # Calculate BERTScore
    print("Calculating BERTScore...")
    P, R, F1 = bert_score(
        predictions, 
        label_list, 
        lang="nl", 
        num_layers=12,
        model_type=args.bertscore_model, 
        verbose=True
    )
    
    # Print results
    model_name = args.model.split("/")[-1]
    print("\n" + "="*70)
    print(f"Model: {args.model_type} ({model_name})")
    print(f"Dataset: Dutch Alpaca ({args.split})")
    print(f"Backend: {args.backend}")
    print("="*70)
    print(f"\nExact Match Accuracy: {accuracy:.4f}")
    print(f"\n=== ROUGE F1 ===")
    for key, value in avg_rouge.items():
        print(f"{key}: {value:.4f}")
    print(f"\n=== BERTScore ===")
    print(f"Precision: {P.mean():.4f}")
    print(f"Recall:    {R.mean():.4f}")
    print(f"F1:        {F1.mean():.4f}")
    print("="*70 + "\n")
    
    # Save results
    results = {
        "model": args.model,
        "model_type": args.model_type,
        "dataset": args.dataset,
        "split": args.split,
        "backend": args.backend,
        "num_examples": len(predictions),
        "exact_match_accuracy": accuracy,
        "rouge": avg_rouge,
        "bertscore": {
            "precision": P.mean().item(),
            "recall": R.mean().item(),
            "f1": F1.mean().item()
        }
    }
    
    output_file = f"dutch_alpaca_results_{model_name}_{args.backend}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Results saved to {output_file}")


if __name__ == '__main__':
    main()
