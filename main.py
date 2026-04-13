"""
Main: End-to-end pipeline for backstory consistency detection.

Usage:
    python main.py --mode=train --data_dir=.
    python main.py --mode=predict --data_dir=. --model=model.pkl
    python main.py --mode=falsify --data_dir=.
"""

import argparse
import os
import sys
import numpy as np
import torch
from typing import List, Dict

from bdh import BDH, BDHParameters
from data_loader import DataLoader, SimpleTokenizer, Example
from feature_extractor import FeatureExtractor, FeatureSet, extract_features_batch
from classifier import ConsistencyClassifier, evaluate_classifier


def get_device() -> torch.device:
    """Get available device with deterministic settings for reproducibility."""
    if torch.cuda.is_available():
        # Enable deterministic algorithms for CUDA
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def create_bdh(vocab_size: int = 256, seq_len: int = 512, checkpoint: str = None) -> BDH:
    """
    Create BDH model for feature extraction.
    
    Args:
        vocab_size: Vocabulary size
        seq_len: Maximum sequence length
        checkpoint: Optional path to pretrained checkpoint
        
    Returns:
        BDH model instance
    """
    params = BDHParameters(
        V=vocab_size,
        T=seq_len,
        H=4,
        N=2048,  # Match boardpath checkpoint
        D=64,
        L=12,    # Match boardpath checkpoint
        dropout=0.1,
        use_rope=True,
        use_abs_pos=False,
    )
    bdh = BDH(params)
    
    # Try to load checkpoint weights (skip vocab-dependent layers)
    # NOTE: We intentionally skip emb/readout as random embeddings 
    # work better for consistency detection than language-tuned ones
    if checkpoint and os.path.exists(checkpoint):
        print(f"Loading checkpoint: {checkpoint}")
        try:
            ckpt = torch.load(checkpoint, map_location='cpu')
            state_dict = ckpt.get('bdh_state_dict', ckpt)
            
            # Filter compatible layers (skip vocab-dependent ones)
            compatible = {}
            for key, value in state_dict.items():
                if 'emb' not in key and 'readout' not in key and 'pos' not in key:
                    # Check shape compatibility
                    if key in bdh.state_dict() and bdh.state_dict()[key].shape == value.shape:
                        compatible[key] = value
            
            if compatible:
                bdh.load_state_dict(compatible, strict=False)
                print(f"  Loaded {len(compatible)} compatible layers from checkpoint")
            else:
                print("  No compatible layers found, using random init")
        except Exception as e:
            print(f"  Warning: Could not load checkpoint: {e}")
    
    return bdh


def run_training(
    data_dir: str,
    model_path: str = 'consistency_model.pkl',
    cv_folds: int = 5,
    checkpoint: str = None,
) -> Dict[str, float]:
    """
    Train consistency classifier.
    
    Args:
        data_dir: Directory with train.csv
        model_path: Path to save model
        cv_folds: Number of CV folds
        
    Returns:
        Training metrics
    """
    print("=" * 60)
    print("BACKSTORY CONSISTENCY DETECTION - TRAINING")
    print("=" * 60)
    
    device = get_device()
    print(f"Device: {device}")
    
    # Load data
    print("\n[1/5] Loading data...")
    loader = DataLoader(data_dir)
    train_examples = loader.load_train()
    print(f"Loaded {len(train_examples)} training examples")
    
    # Create BDH and tokenizer
    print("\n[2/5] Initializing BDH model...")
    tokenizer = SimpleTokenizer(vocab_size=256)
    bdh = create_bdh(vocab_size=256, seq_len=512, checkpoint=checkpoint).to(device)
    bdh.eval()
    print(f"BDH: {sum(p.numel() for p in bdh.parameters())} parameters")
    
    # Create feature extractor
    print("\n[3/5] Computing neuron selectivity...")
    extractor = FeatureExtractor(
        bdh=bdh,
        tokenizer=tokenizer,
        window_size=512,
        stride=256,
        device=str(device),
    )
    
    # Compute selectivity from backstories (as proxy corpus)
    backstory_texts = loader.get_backstories(train_examples)
    extractor.compute_selectivity_from_corpus(backstory_texts[:20])
    print("Selectivity computed from corpus")
    
    # Extract features
    print("\n[4/5] Extracting features...")
    narrative_texts = loader.get_narratives(train_examples)
    
    features = []
    for i, (bs, narr) in enumerate(zip(backstory_texts, narrative_texts)):
        if (i + 1) % 10 == 0:
            print(f"  Processing {i + 1}/{len(backstory_texts)}...")
        try:
            feat_set = extractor.extract_features(bs, narr[:10000])  # Truncate for speed
            features.append(feat_set.to_array())
        except Exception as e:
            print(f"  Warning: Failed on example {i}: {e}")
            features.append(np.zeros(len(FeatureSet.feature_names())))
    
    X = np.array(features)
    y = np.array(loader.get_labels(train_examples))
    
    print(f"Feature matrix shape: {X.shape}")
    print(f"Label distribution: {np.sum(y==1)} consistent, {np.sum(y==0)} contradict")
    
    # Train classifier
    print("\n[5/5] Training classifier...")
    classifier = ConsistencyClassifier(
        n_estimators=100,
        max_depth=3,
        calibrate=True,
    )
    
    metrics = classifier.train(
        X, y,
        feature_names=FeatureSet.feature_names(),
        cv_folds=cv_folds,
    )
    
    # Print results
    print("\n" + "=" * 60)
    print("TRAINING RESULTS")
    print("=" * 60)
    print(f"CV Accuracy: {metrics.get('cv_accuracy_mean', 0):.3f} ± {metrics.get('cv_accuracy_std', 0):.3f}")
    print(f"Train Accuracy: {metrics.get('train_accuracy', 0):.3f}")
    
    # Feature importance
    print("\nFeature Importance:")
    importance = classifier.get_feature_importance()
    for name, imp in sorted(importance.items(), key=lambda x: -x[1])[:5]:
        print(f"  {name}: {imp:.3f}")
    
    # Save model
    classifier.save(model_path)
    print(f"\nModel saved to: {model_path}")
    
    return metrics


def run_prediction(
    data_dir: str,
    model_path: str,
    output_path: str = 'predictions.csv',
    checkpoint: str = None,
):
    """
    Run prediction on test set.
    
    Args:
        data_dir: Directory with test.csv
        model_path: Path to trained model
        output_path: Path to save predictions
        checkpoint: Path to BDH checkpoint (must match training)
    """
    print("=" * 60)
    print("BACKSTORY CONSISTENCY DETECTION - PREDICTION")
    print("=" * 60)
    
    device = get_device()
    
    # Load data
    print("\n[1/4] Loading data...")
    loader = DataLoader(data_dir)
    test_examples = loader.load_test()
    print(f"Loaded {len(test_examples)} test examples")
    
    # Create BDH and feature extractor
    print("\n[2/4] Initializing model...")
    tokenizer = SimpleTokenizer(vocab_size=256)
    bdh = create_bdh(vocab_size=256, seq_len=512, checkpoint=checkpoint).to(device)
    bdh.eval()
    
    extractor = FeatureExtractor(
        bdh=bdh,
        tokenizer=tokenizer,
        window_size=512,
        stride=256,
        device=str(device),
    )
    
    # Load classifier
    classifier = ConsistencyClassifier()
    classifier.load(model_path)
    print(f"Loaded model from: {model_path}")
    
    # Extract features
    print("\n[3/4] Extracting features...")
    backstory_texts = loader.get_backstories(test_examples)
    narrative_texts = loader.get_narratives(test_examples)
    
    features = []
    for i, (bs, narr) in enumerate(zip(backstory_texts, narrative_texts)):
        if (i + 1) % 10 == 0:
            print(f"  Processing {i + 1}/{len(backstory_texts)}...")
        try:
            feat_set = extractor.extract_features(bs, narr[:10000])
            features.append(feat_set.to_array())
        except Exception as e:
            print(f"  Warning: Failed on example {i}: {e}")
            features.append(np.zeros(len(FeatureSet.feature_names())))
    
    X = np.array(features)
    
    # Predict
    print("\n[4/4] Making predictions...")
    results = classifier.predict(X)
    
    # Save predictions in submission format
    with open(output_path, 'w') as f:
        f.write("Story ID,Prediction\n")
        for ex, res in zip(test_examples, results):
            f.write(f"{ex.id},{res.label}\n")
    
    print(f"\nPredictions saved to: {output_path}")
    
    # Summary
    consistent = sum(1 for r in results if r.label == 1)
    contradict = sum(1 for r in results if r.label == 0)
    print(f"\nSummary: {consistent} consistent, {contradict} contradict")


def run_falsification(data_dir: str):
    """
    Run falsification tests.
    
    Tests:
    1. Random backstory should produce weak signals
    2. Swapped backstories should increase contradictions
    """
    print("=" * 60)
    print("FALSIFICATION TESTS")
    print("=" * 60)
    
    device = get_device()
    
    # Load data
    loader = DataLoader(data_dir)
    train_examples = loader.load_train()
    
    # Create pipeline
    tokenizer = SimpleTokenizer(vocab_size=256)
    bdh = create_bdh(vocab_size=256, seq_len=512).to(device)
    bdh.eval()
    
    extractor = FeatureExtractor(
        bdh=bdh,
        tokenizer=tokenizer,
        window_size=512,
        stride=256,
        device=str(device),
    )
    
    # Test 1: Random backstory
    print("\n[Test 1] Random backstory signal strength...")
    random_bs = "This is a completely random backstory with no relation to any character or narrative."
    
    signals = []
    for ex in train_examples[:10]:
        narrative = loader.load_narrative(ex.book_name)[:5000]
        feat = extractor.extract_features(random_bs, narrative)
        signals.append(abs(feat.asymmetric_signal))
    
    avg_random_signal = np.mean(signals)
    print(f"  Average random backstory signal: {avg_random_signal:.4f}")
    print(f"  Status: {'PASS' if avg_random_signal < 0.1 else 'INVESTIGATE'}")
    
    # Test 2: Swapped backstories
    print("\n[Test 2] Swapped backstory effect...")
    
    # Find examples from different characters
    char_to_examples: Dict[str, List[Example]] = {}
    for ex in train_examples:
        char_to_examples.setdefault(ex.character, []).append(ex)
    
    swap_increases = []
    chars = list(char_to_examples.keys())
    
    for char in chars[:2]:
        if len(char_to_examples[char]) >= 1 and len(chars) >= 2:
            ex = char_to_examples[char][0]
            # Find different character's backstory
            other_char = [c for c in chars if c != char][0]
            other_bs = char_to_examples[other_char][0].backstory
            
            narrative = loader.load_narrative(ex.book_name)[:5000]
            
            # Original signal
            orig_feat = extractor.extract_features(ex.backstory, narrative)
            # Swapped signal
            swap_feat = extractor.extract_features(other_bs, narrative)
            
            # Contradiction signal should increase
            increase = swap_feat.asymmetric_signal - orig_feat.asymmetric_signal
            swap_increases.append(increase)
    
    if swap_increases:
        avg_increase = np.mean(swap_increases)
        print(f"  Average signal increase on swap: {avg_increase:.4f}")
        print(f"  Status: {'PASS' if avg_increase > 0 else 'INVESTIGATE'}")
    else:
        print("  Skipped (insufficient data)")
    
    print("\n" + "=" * 60)
    print("FALSIFICATION COMPLETE")


def main():
    parser = argparse.ArgumentParser(
        description="Backstory Consistency Detection using BDH"
    )
    parser.add_argument(
        '--mode',
        choices=['train', 'predict', 'falsify'],
        required=True,
        help="Mode: train, predict, or falsify"
    )
    parser.add_argument(
        '--data_dir',
        default='.',
        help="Directory containing CSV files"
    )
    parser.add_argument(
        '--model',
        default='consistency_model.pkl',
        help="Model file path"
    )
    parser.add_argument(
        '--output',
        default='predictions.csv',
        help="Output predictions file"
    )
    parser.add_argument(
        '--cv',
        type=int,
        default=5,
        help="Number of CV folds"
    )
    parser.add_argument(
        '--checkpoint',
        default=None,
        help="Path to pretrained BDH checkpoint (e.g., boardpath.pt)"
    )
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        run_training(args.data_dir, args.model, args.cv, args.checkpoint)
    elif args.mode == 'predict':
        run_prediction(args.data_dir, args.model, args.output, args.checkpoint)
    elif args.mode == 'falsify':
        run_falsification(args.data_dir)


if __name__ == '__main__':
    main()
