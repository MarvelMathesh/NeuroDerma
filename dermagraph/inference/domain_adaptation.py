"""
Domain Adaptation for DermaGraph
================================

Handles imaging site/device domain shift through:
- Domain adversarial training (DANN)
- Domain-conditional batch normalization
- Feature alignment losses
- Site-aware sampling

This addresses the well-known site bias issue in dermatology datasets.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from typing import Dict, List, Optional, Tuple


class GradientReversalFunction(Function):
    """
    Gradient Reversal Layer for Domain Adversarial Training.
    
    Forward: identity
    Backward: negate gradients by alpha
    """
    
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)
    
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class GradientReversalLayer(nn.Module):
    """Wrapper for gradient reversal function."""
    
    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GradientReversalFunction.apply(x, self.alpha)
    
    def set_alpha(self, alpha: float):
        """Update reversal strength (typically annealed during training)."""
        self.alpha = alpha


class DomainDiscriminator(nn.Module):
    """
    Domain discriminator for adversarial domain adaptation.
    
    Predicts the source domain (imaging site) from features.
    Training with gradient reversal encourages domain-invariant features.
    """
    
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 256,
        num_domains: int = 10,
        dropout: float = 0.3,
    ):
        super().__init__()
        
        self.grl = GradientReversalLayer()
        
        self.discriminator = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_domains),
        )
    
    def forward(
        self,
        features: torch.Tensor,
        alpha: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Forward pass with gradient reversal.
        
        Args:
            features: (N, D) node/patient features
            alpha: Gradient reversal strength (annealed during training)
            
        Returns:
            (N, num_domains) domain logits
        """
        if alpha is not None:
            self.grl.set_alpha(alpha)
        
        reversed_features = self.grl(features)
        return self.discriminator(reversed_features)


class DomainConditionalBatchNorm(nn.Module):
    """
    Domain-Conditional Batch Normalization.
    
    Learns separate affine parameters (gamma, beta) for each domain
    while sharing the batch statistics. This allows the model to
    adapt to different imaging conditions without separate models.
    """
    
    def __init__(
        self,
        num_features: int,
        num_domains: int,
        momentum: float = 0.1,
        eps: float = 1e-5,
    ):
        super().__init__()
        
        self.num_features = num_features
        self.num_domains = num_domains
        self.momentum = momentum
        self.eps = eps
        
        # Shared batch statistics
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
        self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long))
        
        # Per-domain affine parameters
        self.gamma = nn.Parameter(torch.ones(num_domains, num_features))
        self.beta = nn.Parameter(torch.zeros(num_domains, num_features))
    
    def forward(
        self,
        x: torch.Tensor,
        domain_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply domain-conditional batch normalization.
        
        Args:
            x: (N, D) input features
            domain_ids: (N,) domain indices (0 to num_domains-1)
            
        Returns:
            (N, D) normalized features with domain-specific affine
        """
        # Compute batch statistics
        if self.training:
            mean = x.mean(dim=0)
            var = x.var(dim=0, unbiased=False)
            
            with torch.no_grad():
                self.running_mean = (
                    (1 - self.momentum) * self.running_mean + self.momentum * mean
                )
                self.running_var = (
                    (1 - self.momentum) * self.running_var + self.momentum * var
                )
                self.num_batches_tracked += 1
        else:
            mean = self.running_mean
            var = self.running_var
        
        # Normalize
        x_norm = (x - mean) / (var + self.eps).sqrt()
        
        # Apply domain-specific affine
        gamma = self.gamma[domain_ids]  # (N, D)
        beta = self.beta[domain_ids]    # (N, D)
        
        return gamma * x_norm + beta


class DomainAdaptationHead(nn.Module):
    """
    Complete domain adaptation module for DermaGraph.
    
    Combines:
    1. Domain discriminator (adversarial training)
    2. Domain-conditional normalization
    3. Feature alignment loss
    """
    
    def __init__(
        self,
        feature_dim: int,
        num_domains: int = 10,
        hidden_dim: int = 256,
        use_dann: bool = True,
        use_conditional_bn: bool = True,
        use_mmd: bool = False,
    ):
        """
        Args:
            feature_dim: Input feature dimension
            num_domains: Number of imaging sites/domains
            hidden_dim: Hidden dimension for discriminator
            use_dann: Use domain adversarial training
            use_conditional_bn: Use domain-conditional batch norm
            use_mmd: Use Maximum Mean Discrepancy loss
        """
        super().__init__()
        
        self.num_domains = num_domains
        self.use_dann = use_dann
        self.use_conditional_bn = use_conditional_bn
        self.use_mmd = use_mmd
        
        if use_dann:
            self.domain_discriminator = DomainDiscriminator(
                in_dim=feature_dim,
                hidden_dim=hidden_dim,
                num_domains=num_domains,
            )
        
        if use_conditional_bn:
            self.domain_bn = DomainConditionalBatchNorm(
                num_features=feature_dim,
                num_domains=num_domains,
            )
    
    def forward(
        self,
        features: torch.Tensor,
        domain_ids: Optional[torch.Tensor] = None,
        alpha: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through domain adaptation.
        
        Args:
            features: (N, D) input features
            domain_ids: (N,) domain indices (required for training)
            alpha: Gradient reversal strength
            
        Returns:
            Dictionary containing:
            - features: Adapted features
            - domain_logits: Domain predictions (if DANN)
        """
        outputs = {"features": features}
        
        # Apply domain-conditional batch norm
        if self.use_conditional_bn and domain_ids is not None:
            features = self.domain_bn(features, domain_ids)
            outputs["features"] = features
        
        # Domain discrimination
        if self.use_dann:
            domain_logits = self.domain_discriminator(features, alpha)
            outputs["domain_logits"] = domain_logits
        
        return outputs
    
    def compute_domain_loss(
        self,
        domain_logits: torch.Tensor,
        domain_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute domain classification loss.
        
        This loss is minimized by the discriminator but maximized
        by the feature extractor (via gradient reversal).
        """
        return F.cross_entropy(domain_logits, domain_ids)
    
    def compute_mmd_loss(
        self,
        source_features: torch.Tensor,
        target_features: torch.Tensor,
        kernel: str = "rbf",
    ) -> torch.Tensor:
        """
        Compute Maximum Mean Discrepancy between domains.
        
        This directly minimizes the distribution shift between domains.
        """
        if not self.use_mmd:
            return torch.tensor(0.0, device=source_features.device)
        
        def rbf_kernel(x, y, sigma=1.0):
            xx = (x * x).sum(dim=1, keepdim=True)
            yy = (y * y).sum(dim=1, keepdim=True)
            xy = x @ y.t()
            dist = xx - 2 * xy + yy.t()
            return torch.exp(-dist / (2 * sigma ** 2))
        
        def poly_kernel(x, y, degree=2, coef=1.0):
            return (x @ y.t() + coef) ** degree
        
        if kernel == "rbf":
            kernel_fn = rbf_kernel
        else:
            kernel_fn = poly_kernel
        
        n_s = source_features.size(0)
        n_t = target_features.size(0)
        
        # Compute kernel matrices
        k_ss = kernel_fn(source_features, source_features)
        k_tt = kernel_fn(target_features, target_features)
        k_st = kernel_fn(source_features, target_features)
        
        # MMD estimate
        mmd = (
            k_ss.sum() / (n_s * n_s)
            + k_tt.sum() / (n_t * n_t)
            - 2 * k_st.sum() / (n_s * n_t)
        )
        
        return mmd.clamp(min=0)


def compute_dann_alpha(
    epoch: int,
    total_epochs: int,
    gamma: float = 10.0,
) -> float:
    """
    Compute gradient reversal alpha with annealing schedule.
    
    Starts at 0 and gradually increases to 1, allowing the model
    to first learn discriminative features before domain adaptation.
    
    Args:
        epoch: Current epoch
        total_epochs: Total training epochs
        gamma: Annealing rate (higher = faster increase)
        
    Returns:
        Alpha value in [0, 1]
    """
    progress = epoch / total_epochs
    return 2.0 / (1.0 + np.exp(-gamma * progress)) - 1.0


class SiteAwareSampler:
    """
    Site-aware batch sampler for domain adaptation.
    
    Ensures each batch contains samples from multiple sites
    to enable proper domain alignment during training.
    """
    
    def __init__(
        self,
        site_ids: List[int],
        batch_size: int,
        min_sites_per_batch: int = 3,
        shuffle: bool = True,
    ):
        """
        Args:
            site_ids: List of site IDs for each sample
            batch_size: Desired batch size
            min_sites_per_batch: Minimum number of unique sites per batch
            shuffle: Whether to shuffle samples
        """
        self.site_ids = torch.tensor(site_ids)
        self.batch_size = batch_size
        self.min_sites = min_sites_per_batch
        self.shuffle = shuffle
        
        # Group samples by site
        self.site_to_indices = {}
        for idx, site in enumerate(site_ids):
            if site not in self.site_to_indices:
                self.site_to_indices[site] = []
            self.site_to_indices[site].append(idx)
        
        self.sites = list(self.site_to_indices.keys())
    
    def __iter__(self):
        """Yield balanced batches."""
        # Shuffle within each site
        site_indices = {}
        for site in self.sites:
            indices = self.site_to_indices[site].copy()
            if self.shuffle:
                np.random.shuffle(indices)
            site_indices[site] = iter(indices)
        
        while True:
            batch = []
            sites_in_batch = set()
            
            # Sample from different sites
            available_sites = [s for s in self.sites if True]  # Reset
            np.random.shuffle(available_sites)
            
            for site in available_sites:
                if len(batch) >= self.batch_size:
                    break
                
                try:
                    idx = next(site_indices[site])
                    batch.append(idx)
                    sites_in_batch.add(site)
                except StopIteration:
                    continue
            
            if len(batch) == 0:
                break
            
            if len(sites_in_batch) >= self.min_sites or len(batch) >= self.batch_size:
                yield batch
    
    def __len__(self):
        """Approximate number of batches."""
        return len(self.site_ids) // self.batch_size


# Import numpy at module level for compute_dann_alpha
import numpy as np
