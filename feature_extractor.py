"""
FeatureExtractor: Complete feature extraction pipeline for backstory consistency.

Aggregates all BDH-native signals:
- Hebbian alignment (selectivity-weighted)
- Sparsity (relative primed vs unprimed)
- State stability (divergence tracking)
- Attention diffusion
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from synapse_tracker import (
    SynapseTracker,
    ActivationSignature,
    compute_hebbian_alignment,
    compute_sparsity_features,
    compute_stability_features,
    compute_attention_features,
)


@dataclass
class FeatureSet:
    """Complete feature vector with named components."""
    # Hebbian alignment (Group A)
    y_weighted_overlap: float
    y_exclusive: float
    y_missing: float
    asymmetric_signal: float
    x_weighted_overlap: float
    
    # Stability (Group C)
    divergence_final: float
    
    def to_array(self) -> np.ndarray:
        """Convert to numpy array for classification."""
        return np.array([
            self.y_weighted_overlap,
            self.y_exclusive,
            self.y_missing,
            self.asymmetric_signal,
            self.x_weighted_overlap,
            self.divergence_final,
        ])
    
    @staticmethod
    def feature_names() -> List[str]:
        """Return ordered feature names."""
        return [
            'y_weighted_overlap',
            'y_exclusive',
            'y_missing',
            'asymmetric_signal',
            'x_weighted_overlap',
            'divergence_final',
        ]


class FeatureExtractor:
    """
    Extract complete feature set for backstory consistency detection.
    
    Pipeline:
    1. Get backstory activation signature
    2. Get narrative chunk signatures (primed + unprimed)
    3. Compute Hebbian alignment
    4. Compute relative sparsity
    5. Compute stability features
    6. Aggregate across chunks
    """
    
    def __init__(
        self, 
        bdh,
        tokenizer,
        window_size: int = 512,
        stride: int = 256,
        device: str = 'cpu'
    ):
        """
        Args:
            bdh: BDH model instance
            tokenizer: Tokenizer for text -> tokens
            window_size: Sliding window size in tokens
            stride: Window stride in tokens
            device: Device for computation
        """
        self.tracker = SynapseTracker(bdh)
        self.tokenizer = tokenizer
        self.window_size = window_size
        self.stride = stride
        self.device = device
        self.bdh = bdh
        
        # Selectivity weights (will be computed from corpus)
        self.selectivity: Optional[torch.Tensor] = None
    
    def compute_selectivity_from_corpus(self, texts: List[str]):
        """
        Compute neuron selectivity weights from a text corpus.
        
        Args:
            texts: List of text samples
        """
        corpus_tokens = []
        for text in texts:
            tokens = self.tokenize(text)
            if len(tokens) > 0:
                # Take first window
                tokens = tokens[:self.window_size]
                corpus_tokens.append(tokens)
        
        self.selectivity = self.tracker.compute_selectivity(corpus_tokens)
    
    def tokenize(self, text: str) -> torch.Tensor:
        """
        Tokenize text to tensor.
        
        Args:
            text: Input text
            
        Returns:
            Token tensor [T]
        """
        if hasattr(self.tokenizer, 'encode'):
            tokens = self.tokenizer.encode(text)
        else:
            # Simple character-level fallback
            tokens = [ord(c) % self.bdh.emb.num_embeddings for c in text]
        
        return torch.tensor(tokens, dtype=torch.long, device=self.device)
    
    def chunk_narrative(self, narrative_tokens: torch.Tensor) -> List[torch.Tensor]:
        """
        Split narrative into overlapping chunks.
        
        Args:
            narrative_tokens: Full narrative token tensor
            
        Returns:
            List of chunk tensors
        """
        chunks = []
        start = 0
        
        while start < len(narrative_tokens):
            end = min(start + self.window_size, len(narrative_tokens))
            chunk = narrative_tokens[start:end]
            
            # Pad if necessary
            if len(chunk) < self.window_size:
                padding = torch.zeros(
                    self.window_size - len(chunk),
                    dtype=torch.long,
                    device=self.device
                )
                chunk = torch.cat([chunk, padding])
            
            chunks.append(chunk)
            start += self.stride
            
            # Prevent infinite loop
            if end >= len(narrative_tokens):
                break
        
        return chunks
    
    def create_noise_backstory(self, backstory_tokens: torch.Tensor) -> torch.Tensor:
        """
        Create shuffled backstory as semantic control.
        
        Preserves vocabulary distribution, destroys meaning.
        
        Args:
            backstory_tokens: Original backstory tokens
            
        Returns:
            Shuffled token tensor
        """
        perm = torch.randperm(len(backstory_tokens))
        return backstory_tokens[perm]
    
    def extract_chunk_features(
        self,
        chunk_tokens: torch.Tensor,
        backstory_sig: ActivationSignature,
        noise_sig: ActivationSignature,
    ) -> Dict[str, float]:
        """
        Extract features for a single narrative chunk.
        
        Args:
            chunk_tokens: Narrative chunk tokens
            backstory_sig: Real backstory activation signature
            noise_sig: Noise backstory activation signature
            
        Returns:
            Dict of features
        """
        # Get chunk signature
        chunk_sig = self.tracker.get_activation_signature(chunk_tokens)
        
        # Hebbian alignment (real backstory vs narrative)
        real_alignment = compute_hebbian_alignment(
            backstory_sig, chunk_sig, self.selectivity
        )
        
        # Hebbian alignment (noise backstory vs narrative)
        noise_alignment = compute_hebbian_alignment(
            noise_sig, chunk_sig, self.selectivity
        )
        
        # Get unprimed signature for sparsity/stability comparison
        # Compare backstory to chunk - divergence indicates how different they are
        
        # Stability features - compare backstory vs narrative chunk
        stability_feats = compute_stability_features(backstory_sig, chunk_sig)
        
        # Combine all
        features = {
            **real_alignment,
            # Pruned sparsity/attention/slope features
            'divergence_final': stability_feats['divergence_final'],
        }
        
        # Add contrastive differences (real - noise)
        for key in real_alignment:
            features[f'{key}_diff'] = real_alignment[key] - noise_alignment.get(key, 0)
        
        return features
    
    def extract_features(
        self,
        backstory_text: str,
        narrative_text: str,
    ) -> FeatureSet:
        """
        Extract complete feature set for a backstory-narrative pair.
        
        Args:
            backstory_text: Hypothetical backstory text
            narrative_text: Full narrative text
            
        Returns:
            FeatureSet with all features
        """
        # Tokenize
        backstory_tokens = self.tokenize(backstory_text)
        narrative_tokens = self.tokenize(narrative_text)
        
        # Ensure backstory fits in window
        if len(backstory_tokens) > self.window_size:
            backstory_tokens = backstory_tokens[:self.window_size]
        
        # Get backstory signatures
        backstory_sig = self.tracker.get_activation_signature(backstory_tokens)
        
        noise_tokens = self.create_noise_backstory(backstory_tokens)
        noise_sig = self.tracker.get_activation_signature(noise_tokens)
        
        # Chunk narrative
        chunks = self.chunk_narrative(narrative_tokens)
        
        # Extract features for each chunk
        all_chunk_features: List[Dict[str, float]] = []
        
        for chunk in chunks:
            chunk_feats = self.extract_chunk_features(
                chunk, backstory_sig, noise_sig
            )
            all_chunk_features.append(chunk_feats)
        
        # Aggregate across chunks
        aggregated = self._aggregate_features(all_chunk_features)
        
        return self._to_feature_set(aggregated)
    
    def _aggregate_features(
        self, 
        chunk_features: List[Dict[str, float]]
    ) -> Dict[str, float]:
        """
        Aggregate chunk-level features into narrative-level features.
        
        Uses mean for most features, max for spike detection.
        
        Args:
            chunk_features: List of per-chunk feature dicts
            
        Returns:
            Aggregated feature dict
        """
        if not chunk_features:
            # Return zeros if no chunks
            return {name: 0.0 for name in FeatureSet.feature_names()}
        
        aggregated = {}
        
        # Collect all keys
        all_keys = set()
        for cf in chunk_features:
            all_keys.update(cf.keys())
        
        for key in all_keys:
            values = [cf.get(key, 0.0) for cf in chunk_features]
            
            # Use mean for alignment/sparsity, max for spike-like features
            if 'exclusive' in key or 'divergence' in key:
                aggregated[key] = np.max(values)
            elif 'missing' in key:
                # For missing, we want the chunk that covers the MOST (lowest missing score)
                # "Did at least one chunk mention the backstory?"
                aggregated[key] = np.min(values)
            else:
                aggregated[key] = np.mean(values)
        
        return aggregated
    
    def _to_feature_set(self, features: Dict[str, float]) -> FeatureSet:
        """Convert dict to FeatureSet dataclass."""
        return FeatureSet(
            y_weighted_overlap=features.get('y_weighted_overlap', 0.0),
            y_exclusive=features.get('y_exclusive', 0.0),
            y_missing=features.get('y_missing', 0.0),
            asymmetric_signal=features.get('asymmetric_signal', 0.0),
            x_weighted_overlap=features.get('x_weighted_overlap', 0.0),
            divergence_final=features.get('divergence_final', 0.0),
        )


def extract_features_batch(
    extractor: FeatureExtractor,
    backstories: List[str],
    narratives: List[str],
) -> np.ndarray:
    """
    Extract features for a batch of examples.
    
    Args:
        extractor: FeatureExtractor instance
        backstories: List of backstory texts
        narratives: List of narrative texts
        
    Returns:
        Feature matrix [N, F]
    """
    features = []
    
    for bs, narr in zip(backstories, narratives):
        try:
            feat_set = extractor.extract_features(bs, narr)
            features.append(feat_set.to_array())
        except Exception as e:
            print(f"Warning: Feature extraction failed: {e}")
            features.append(np.zeros(len(FeatureSet.feature_names())))
    
    return np.array(features)
