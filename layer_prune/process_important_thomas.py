import torch
import argparse
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch import nn
import os

def spars(tensor, top_ratio=0.2):
    """Return a mask keeping top `top_ratio` of absolute values in the tensor."""
    top_k = int(tensor.numel() * top_ratio)
    # Find indices of the k largest absolute values
    # .abs() takes absolute value, .view(-1) flattens to 1D
    # .argsort(descending=True) sorts from largest to smallest
    # [:k] takes only the top k indices
    indices = torch.argsort(tensor.abs().view(-1), descending=True)[:top_k]
    mask = torch.zeros_like(tensor)
    # Set the top k positions to True (1)
    # .view(-1) flattens mask to 1D, then we index and set to 1
    mask.view(-1)[indices] = 1
    return mask

def merge_single_target(layers, lora_dict, merge_layers, device):
    """Merge multiple layers into a single first target layer."""
    target_layer = merge_layers[0]
    to_be_merged_layers = merge_layers[1:]
    print(f"Merging layers {merge_layers} into target layer {target_layer}")

    for name_param_list in zip(*[layers[l].named_parameters() for l in merge_layers]):
        names = [np[0] for np in name_param_list]
        params = [np[1] for np in name_param_list]

        # Skip layernorm parameters
        if 'layernorm' in names[0].lower():
            continue
        if not all(n == names[0] for n in names):
            continue

        merged_param = params[0].clone()
        for i, param in enumerate(params[1:], 1):
            layer_id = merge_layers[i]
            lora_name = f'base_model.model.model.layers.{layer_id}.{names[i].replace("weight","default.weight")}'
            
            if lora_name not in lora_dict:
                print(f"Warning: {lora_name} not found in lora_dict, skipping")
                continue
                
            grad_score = lora_dict[lora_name]
            # Get pre-computed importance mask (already boolean, top 20% of gradients)
            mask = spars(grad_score).to(device)
            # Check if target and donor have same sign (both + or both -)
            same_sign = (params[0] * param) > 0
            # Combine conditions: merge only where BOTH are true
            merge_mask = (mask.bool() & same_sign).float()
            param.requires_grad = False
            merged_param += param * merge_mask

        with torch.no_grad():
            params[0].copy_(merged_param)

    return target_layer, to_be_merged_layers

def merge_pairwise(layers, lora_dict, merge_pairs, device):
    """Merge adjacent layer pairs, where each pair [l1, l2] merges l2 into l1."""
    pruned_layers = []
    
    for l1, l2 in merge_pairs:
        print(f"Merging layer {l2} into layer {l1}")
        
        for (name1, p1), (name2, p2) in zip(
            layers[l1].named_parameters(), 
            layers[l2].named_parameters()
        ):
            # Skip if names don't match or if it's a layernorm parameter
            if name1 != name2 or 'layernorm' in name1.lower():
                continue
            
            # Get the LoRA gradient scores for both layers
            lora_name1 = f'base_model.model.model.layers.{l1}.{name1.replace("weight","default.weight")}'
            lora_name2 = f'base_model.model.model.layers.{l2}.{name2.replace("weight","default.weight")}'
            
            if lora_name1 not in lora_dict or lora_name2 not in lora_dict:
                print(f"Warning: LoRA names not found, skipping parameter {name1}")
                continue
            
            # CORRECTED: Use individual masks, not intersection
            # Option 1: Use mask from layer 2 (the donor layer)
            mask2 = spars(lora_dict[lora_name2]).to(device)
            
            # Check sign agreement
            same_sign = (p1 * p2) > 0
            
            # Merge mask: important in donor AND same sign
            merge_mask = (mask2.bool() & same_sign).float()
            
            # Add weighted donor parameters to target
            p1.data += p2.data * merge_mask
            p2.requires_grad = False
        
        pruned_layers.append(l2)
    
    return pruned_layers

def merge_pairwise_aggressive(layers, lora_dict, merge_pairs, device, alpha=0.5):
    """
    More aggressive pairwise merging using weighted average.
    This will result in more parameter changes and potentially better compression.
    """
    pruned_layers = []
    
    for l1, l2 in merge_pairs:
        print(f"Merging layer {l2} into layer {l1} (aggressive mode, alpha={alpha})")
        
        for (name1, p1), (name2, p2) in zip(
            layers[l1].named_parameters(), 
            layers[l2].named_parameters()
        ):
            if name1 != name2 or 'layernorm' in name1.lower():
                continue
            
            lora_name1 = f'base_model.model.model.layers.{l1}.{name1.replace("weight","default.weight")}'
            lora_name2 = f'base_model.model.model.layers.{l2}.{name2.replace("weight","default.weight")}'
            
            if lora_name1 not in lora_dict or lora_name2 not in lora_dict:
                continue
            
            # Get importance masks for both layers
            mask1 = spars(lora_dict[lora_name1]).to(device)
            mask2 = spars(lora_dict[lora_name2]).to(device)
            
            # Combined importance mask (OR operation)
            combined_mask = (mask1.bool() | mask2.bool()).float()
            same_sign = (p1 * p2) > 0
            merge_mask = (combined_mask & same_sign).float()
            
            # Weighted merge: alpha * p1 + (1-alpha) * p2 where both are important
            p1_contribution = p1.data * alpha
            p2_contribution = p2.data * (1 - alpha)
            
            # Apply merge only where mask indicates
            merged_values = (p1_contribution + p2_contribution) * merge_mask
            unchanged_values = p1.data * (1 - merge_mask)
            
            p1.data = merged_values + unchanged_values
            p2.requires_grad = False
        
        pruned_layers.append(l2)
    
    return pruned_layers

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--lora_a_template", type=str, default="/scratch-shared/thomaso/swift/alpaca-nl/lora_grad_lora_a_step{step}_llama.pth")
    parser.add_argument("--lora_b_template", type=str, default="/scratch-shared/thomaso/swift/alpaca-nl/lora_grad_lora_b_step{step}_llama.pth")
    parser.add_argument("--num_steps", type=int, default=40)
    parser.add_argument("--merge_mode", type=str, default="pairwise", 
                       choices=["single", "pairwise", "pairwise_aggressive"], 
                       help="Merging mode")
    parser.add_argument("--merge_layers", type=int, nargs="+", default=[17,18,19,30], 
                       help="Layers to merge into single target (for single mode)")
    parser.add_argument("--merge_pairs", type=int, nargs="+", default=[18,19,20,21,22,23,24,25,26,27,28,29], 
                       help="Layers to merge in pairs (even number of entries)")
    parser.add_argument("--merge_alpha", type=float, default=0.5,
                       help="Weight for aggressive pairwise merging (0.5 = equal weight)")
    parser.add_argument("--output_dir", type=str, default="/scratch-shared/thomaso/gradprune/merged-pairwise")
    args = parser.parse_args()

    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model and tokenizer
    print(f"Loading model from {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16).to(device)
    
    initial_params = sum(p.numel() for p in model.parameters())
    print(f"Model has {initial_params:,} parameters before pruning")
    
    layers = model.model.layers
    print(f"Model has {len(layers)} layers initially")

    # Aggregate LoRA gradient scores
    print("\nAggregating LoRA gradient scores...")
    lora_dict = {}
    for step in tqdm(range(args.num_steps), desc="Loading LoRA gradients"):
        lora_a_path = args.lora_a_template.format(step=step)
        lora_b_path = args.lora_b_template.format(step=step)
        
        if not os.path.exists(lora_a_path) or not os.path.exists(lora_b_path):
            print(f"Warning: LoRA files for step {step} not found, skipping")
            continue
            
        lora_a = torch.load(lora_a_path, map_location=device)
        lora_b = torch.load(lora_b_path, map_location=device)
        
        for k, a_grad in lora_a.items():
            b_grad = lora_b[k.replace("lora_A", "lora_B")]
            score = torch.square(torch.mm(b_grad, a_grad))
            key = k.replace(".lora_A", "")
            lora_dict[key] = score if key not in lora_dict else lora_dict[key] + score
        
        del lora_a, lora_b

    print(f"Collected gradient scores for {len(lora_dict)} parameters")

    # Merge layers based on mode
    print(f"\nMerging layers using {args.merge_mode} mode...")
    if args.merge_mode == "single":
        target_layer, to_be_merged_layers = merge_single_target(layers, lora_dict, args.merge_layers, device)
        pruned_layers = to_be_merged_layers
    elif args.merge_mode == "pairwise":
        assert len(args.merge_pairs) % 2 == 0, "merge_pairs must have even number of entries for pairing"
        pairs = [(args.merge_pairs[i], args.merge_pairs[i+1]) for i in range(0, len(args.merge_pairs), 2)]
        pruned_layers = merge_pairwise(layers, lora_dict, pairs, device)
    elif args.merge_mode == "pairwise_aggressive":
        assert len(args.merge_pairs) % 2 == 0, "merge_pairs must have even number of entries for pairing"
        pairs = [(args.merge_pairs[i], args.merge_pairs[i+1]) for i in range(0, len(args.merge_pairs), 2)]
        pruned_layers = merge_pairwise_aggressive(layers, lora_dict, pairs, device, args.merge_alpha)
    else:
        pruned_layers = []

    # Prune donor layers
    print(f"\nPruning {len(pruned_layers)} layers: {pruned_layers}")
    new_layers = nn.ModuleList([l for i, l in enumerate(layers) if i not in pruned_layers])
    model.model.layers = new_layers
    
    # Update config
    model.config.num_hidden_layers = len(new_layers)
    print(f"Model now has {len(new_layers)} layers")
    print(model.config)
    # Calculate final parameters
    final_params = sum(p.numel() for p in model.parameters())
    reduction = (1 - final_params / initial_params) * 100
    print(f"\nFinal model has {final_params:,} parameters")
    print(f"Parameter reduction: {reduction:.2f}%")

    # Save model and tokenizer
    print(f"\nSaving model to {args.output_dir}")
    model.save_pretrained(args.output_dir, safe_serialization=False)
    tokenizer.save_pretrained(args.output_dir)
    print("Success!")

if __name__ == "__main__":
    main()