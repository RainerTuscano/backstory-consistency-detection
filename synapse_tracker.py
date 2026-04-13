"""
SynapseTracker: Extract activation signatures from BDH's internal dynamics.

This module leverages BDH's unique properties:
- Hebbian plasticity: synapses strengthen for specific concepts
- Sparse, positive activations: interpretable firing patterns
- Monosemanticity: individual neurons encode specific concepts
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class ActivationSignature:
    """Activation pattern from a single BDH forward pass."""
    x_active: List[torch.Tensor]      # Pre-gate binary masks [L, N]
    y_active: List[torch.Tensor]      # Post-gate binary masks [L, N]
    x_magnitude: List[torch.Tensor]   # Pre-gate activation strengths
    y_magnitude: List[torch.Tensor]   # Post-gate activation strengths
    attention_entropy: List[float]    # Per-layer attention entropy
    v_ast_states: List[torch.Tensor]  # Per-layer latent states


class SynapseTracker:
    """
    Track neuron activation patterns in BDH.
    
    Provides:
    - Activation signature extraction
    - Selectivity-weighted overlap computation
    - Hebbian alignment features
    """
    
    def __init__(self, bdh, threshold: float = 0.01):
        """
        Args:
            bdh: BDH model instance
            threshold: Activation threshold for binary masks
        """
        self.bdh = bdh
        self.threshold = threshold
        self.N = bdh.N
        self.L = bdh.L
        
        # Selectivity weights (computed lazily)
        self._selectivity: Optional[torch.Tensor] = None
    
    @torch.no_grad()
    def get_activation_signature(self, tokens: torch.Tensor) -> ActivationSignature:
        """
        Extract activation signature from BDH processing.
        
        Args:
            tokens: Input token tensor [T] or [B, T]
            
        Returns:
            ActivationSignature with per-layer activation data
        """
        if tokens.dim() == 1:
            tokens = tokens.unsqueeze(0)
        
        self.bdh.eval()
        
        # Run with capture_frames=True to get internal states
        logits, output_frames, x_frames, y_frames, attn_frames, logits_frames = \
            self.bdh(tokens, capture_frames=True)
        
        signature = ActivationSignature(
            x_active=[],
            y_active=[],
            x_magnitude=[],
            y_magnitude=[],
            attention_entropy=[],
            v_ast_states=[]
        )
        
        for layer_idx, (x, y, attn) in enumerate(zip(x_frames, y_frames, attn_frames)):
            # x, y: [T, N] (already reshaped in BDH._capture_frame)
            
            # Binary activation masks
            x_mask = (x > self.threshold).float()
            y_mask = (y > self.threshold).float()
            
            signature.x_active.append(x_mask)
            signature.y_active.append(y_mask)
            
            # Activation magnitudes
            signature.x_magnitude.append(x)
            signature.y_magnitude.append(y)
            
            # Attention entropy (average over positions)
            # attn: [B, T, T] after mean over heads
            attn_probs = F.softmax(attn[0], dim=-1)  # [T, T]
            entropy = -(attn_probs * torch.log(attn_probs + 1e-10)).sum(dim=-1).mean()
            signature.attention_entropy.append(entropy.item())
        
        return signature
    
    def compute_selectivity(self, corpus_tokens: List[torch.Tensor]) -> torch.Tensor:
        """
        Compute neuron selectivity using IDF-style weighting.
        
        Neurons that fire rarely across the corpus are more informative.
        
        Args:
            corpus_tokens: List of token sequences from training corpus
            
        Returns:
            Selectivity weights [N]
        """
        activation_counts = torch.zeros(self.N, device=next(self.bdh.parameters()).device)
        
        for tokens in corpus_tokens:
            sig = self.get_activation_signature(tokens)
            
            # Count activations across all layers (y = post-gate is more meaningful)
            for y_mask in sig.y_active:
                # Mean over tokens, then sum contributions
                activation_counts += y_mask.mean(dim=0).to(activation_counts.device)
        
        # IDF-style: rare neurons get high weight
        # log(N_samples / (count + 1)) normalized
        idf = torch.log(len(corpus_tokens) / (activation_counts + 1))
        
        # Normalize to [0, 1]
        selectivity = (idf - idf.min()) / (idf.max() - idf.min() + 1e-10)
        
        self._selectivity = selectivity
        return selectivity
    
    def weighted_overlap(
        self, 
        sig_a: ActivationSignature, 
        sig_b: ActivationSignature,
        selectivity: Optional[torch.Tensor] = None
    ) -> Dict[str, float]:
        """
        Compute selectivity-weighted overlap between two activation signatures.
        
        Args:
            sig_a: First signature (e.g., backstory)
            sig_b: Second signature (e.g., narrative chunk)
            selectivity: Neuron selectivity weights [N]
            
        Returns:
            Dict with overlap metrics
        """
        if selectivity is None:
            selectivity = self._selectivity
        if selectivity is None:
            # Default: uniform weights
            selectivity = torch.ones(self.N)
        
        device = selectivity.device
        
        results = {}
        
        for name, active_a, active_b in [
            ('x', sig_a.x_active, sig_b.x_active),
            ('y', sig_a.y_active, sig_b.y_active)
        ]:
            # Stack across layers and average over tokens
            # Result: [L, N] binary masks (was neuron ever active?)
            a_pattern = torch.stack([m.mean(dim=0) for m in active_a]).to(device)
            b_pattern = torch.stack([m.mean(dim=0) for m in active_b]).to(device)
            
            # Binarize at layer level
            a_binary = (a_pattern > 0).float()
            b_binary = (b_pattern > 0).float()
            
            # Weighted overlap: how much do they agree, weighted by selectivity?
            weighted_a = a_binary * selectivity.unsqueeze(0)
            weighted_b = b_binary * selectivity.unsqueeze(0)
            
            intersection = (weighted_a * weighted_b).sum()
            union = weighted_a.sum() + 1e-6
            
            results[f'{name}_weighted_overlap'] = (intersection / union).item()
            
            # Exclusive: neurons in B but not A (narrative introduces new concepts)
            exclusive = ((b_binary > 0) & (a_binary == 0)).float()
            results[f'{name}_exclusive'] = (exclusive * selectivity.unsqueeze(0)).mean().item()
            
            # Missing: neurons in A but not B (backstory concepts not in narrative)
            missing = ((a_binary > 0) & (b_binary == 0)).float()
            results[f'{name}_missing'] = (missing * selectivity.unsqueeze(0)).mean().item()
        
        return results


def compute_hebbian_alignment(
    backstory_sig: ActivationSignature,
    narrative_sig: ActivationSignature,
    selectivity: Optional[torch.Tensor] = None
) -> Dict[str, float]:
    """
    Compute Hebbian alignment features between backstory and narrative.
    
    This measures whether neurons that fired for backstory concepts
    also fire during relevant narrative moments.
    
    Args:
        backstory_sig: Activation signature from backstory
        narrative_sig: Activation signature from narrative chunk
        selectivity: Optional neuron selectivity weights
        
    Returns:
        Dict of alignment features
    """
    tracker = SynapseTracker.__new__(SynapseTracker)
    tracker.N = backstory_sig.y_active[0].shape[-1]
    tracker._selectivity = selectivity
    
    # Get weighted overlap metrics
    overlap_features = tracker.weighted_overlap(
        backstory_sig, narrative_sig, selectivity
    )
    
    # Asymmetric signal: exclusive matters more than missing
    asymmetric = (
        2.0 * overlap_features['y_exclusive'] - 
        0.5 * overlap_features['y_missing']
    )
    overlap_features['asymmetric_signal'] = asymmetric
    
    return overlap_features


def compute_sparsity_features(
    primed_sig: ActivationSignature,
    unprimed_sig: ActivationSignature
) -> Dict[str, float]:
    """
    Compute relative sparsity features.
    
    We compare primed (with backstory) vs unprimed (baseline) to isolate
    sparsity changes caused by the backstory injection.
    
    Args:
        primed_sig: Signature with backstory conditioning
        unprimed_sig: Baseline signature without conditioning
        
    Returns:
        Dict of sparsity features
    """
    features = {}
    
    for name, primed_active, unprimed_active in [
        ('x', primed_sig.x_active, unprimed_sig.x_active),
        ('y', primed_sig.y_active, unprimed_sig.y_active)
    ]:
        # Sparsity = fraction of zeros
        primed_sparsity = [
            (m == 0).float().mean().item() for m in primed_active
        ]
        unprimed_sparsity = [
            (m == 0).float().mean().item() for m in unprimed_active
        ]
        
        # Delta: positive = primed is sparser (good), negative = denser (confusion)
        features[f'{name}_sparsity_delta'] = (
            np.mean(primed_sparsity) - np.mean(unprimed_sparsity)
        )
        
        # Trend across layers
        features[f'{name}_sparsity_trend'] = (
            primed_sparsity[-1] - primed_sparsity[0]
        )
    
    # Gating effectiveness: y should be sparser than x
    primed_x_sparsity = np.mean([(m == 0).float().mean().item() for m in primed_sig.x_active])
    primed_y_sparsity = np.mean([(m == 0).float().mean().item() for m in primed_sig.y_active])
    unprimed_x_sparsity = np.mean([(m == 0).float().mean().item() for m in unprimed_sig.x_active])
    unprimed_y_sparsity = np.mean([(m == 0).float().mean().item() for m in unprimed_sig.y_active])
    
    primed_gating = primed_y_sparsity - primed_x_sparsity
    unprimed_gating = unprimed_y_sparsity - unprimed_x_sparsity
    
    features['gating_delta'] = primed_gating - unprimed_gating
    
    return features


def compute_stability_features(
    primed_sig: ActivationSignature,
    unprimed_sig: ActivationSignature
) -> Dict[str, float]:
    """
    Compute state stability features (lightweight hysteresis).
    
    We track whether primed/unprimed states diverge and whether
    that divergence grows over layers.
    
    Args:
        primed_sig: Signature with backstory conditioning
        unprimed_sig: Baseline signature
        
    Returns:
        Dict of stability features
    """
    # Compare y activations across layers (post-gate is semantic level)
    divergences = []
    
    for primed_y, unprimed_y in zip(primed_sig.y_active, unprimed_sig.y_active):
        # Average over time dimension to get [N] neuron pattern, handles different sequence lengths
        primed_pattern = primed_y.float().mean(dim=0)  # [N]
        unprimed_pattern = unprimed_y.float().mean(dim=0)  # [N]
        
        # L2 distance between neuron activation patterns
        div = torch.norm(primed_pattern - unprimed_pattern).item()
        divergences.append(div)
    
    # Divergence slope: positive = growing divergence (stronger signal)
    if len(divergences) > 1:
        slope = np.polyfit(range(len(divergences)), divergences, 1)[0]
    else:
        slope = 0.0
    
    return {
        'divergence_slope': slope,
        'divergence_final': divergences[-1] if divergences else 0.0,
        'divergence_mean': np.mean(divergences),
    }


def compute_attention_features(
    primed_sig: ActivationSignature,
    unprimed_sig: ActivationSignature
) -> Dict[str, float]:
    """
    Compute attention diffusion features.
    
    Higher entropy = more diffuse attention = less focused.
    
    Args:
        primed_sig: Signature with backstory conditioning
        unprimed_sig: Baseline signature
        
    Returns:
        Dict of attention features
    """
    primed_entropy = np.mean(primed_sig.attention_entropy)
    unprimed_entropy = np.mean(unprimed_sig.attention_entropy)
    
    return {
        'attention_entropy_delta': primed_entropy - unprimed_entropy,
        'attention_entropy_mean': primed_entropy,
    }
