"""
Research-Grade Concept Bottleneck Model
=======================================

Pure neuro-symbolic concept bottleneck without MLP bypass.
All predictions flow through interpretable clinical concepts.

Key features:
- No MLP bypass (pure interpretability)
- Concept regularization (sparsity + diversity + orthogonality)
- Concept intervention capability
- Gradient-weighted concept importance
- Learnable temperature with scheduling
- Patient-level context conditioning (NEW)
- Entropy-constrained concept weights (NEW)

Novel contributions:
1. Per-concept learnable temperature scaling
2. Temperature warmup and annealing schedules
3. Adaptive temperature based on calibration error
4. Orthogonality regularization for concept decorrelation
5. Patient embedding conditioning for context-aware concepts
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List
import math


class LearnableTemperature(nn.Module):
    """
    Learnable temperature scaling for concept calibration.
    
    Supports multiple scheduling strategies:
    - 'learnable': Fully learned temperature per concept
    - 'warmup': Start cold (high temp) and anneal to learned value
    - 'cosine': Cosine annealing between bounds
    - 'adaptive': Adjust based on calibration error
    
    This is critical for well-calibrated concept probabilities
    in medical AI applications.
    """
    
    def __init__(
        self,
        num_concepts: int = 5,
        init_temperature: float = 1.0,
        min_temperature: float = 0.1,
        max_temperature: float = 5.0,
        schedule: str = "learnable",
    ):
        """
        Args:
            num_concepts: Number of concepts
            init_temperature: Initial temperature value
            min_temperature: Lower bound for temperature
            max_temperature: Upper bound for temperature
            schedule: 'learnable', 'warmup', 'cosine', or 'adaptive'
        """
        super().__init__()
        
        self.num_concepts = num_concepts
        self.min_temperature = min_temperature
        self.max_temperature = max_temperature
        self.schedule = schedule
        self.init_temperature = init_temperature
        
        # Learnable log-temperature (parameterized in log-space for stability)
        # Using log ensures temperature is always positive
        self.log_temperatures = nn.Parameter(
            torch.ones(num_concepts) * math.log(init_temperature)
        )
        
        # For warmup/annealing schedules
        self.register_buffer("warmup_progress", torch.tensor(0.0))
        self.register_buffer("current_epoch", torch.tensor(0))
        self.register_buffer("total_epochs", torch.tensor(100))
        
        # For adaptive schedule: track calibration error
        self.register_buffer("calibration_errors", torch.zeros(num_concepts))
        self.register_buffer("calibration_ema_decay", torch.tensor(0.99))
    
    def get_temperatures(self) -> torch.Tensor:
        """Get current temperature values respecting schedule and bounds."""
        # Base temperature from learned parameters
        base_temp = self.log_temperatures.exp()
        
        if self.schedule == "learnable":
            # Pure learnable - just clamp to bounds
            temps = base_temp.clamp(self.min_temperature, self.max_temperature)
            
        elif self.schedule == "warmup":
            # Warmup: start at max_temp and anneal to learned temp
            progress = self.warmup_progress.clamp(0, 1)
            warmup_temp = self.max_temperature * (1 - progress) + base_temp * progress
            temps = warmup_temp.clamp(self.min_temperature, self.max_temperature)
            
        elif self.schedule == "cosine":
            # Cosine annealing between max and min
            progress = self.current_epoch.float() / max(self.total_epochs.float(), 1)
            cos_factor = 0.5 * (1 + torch.cos(torch.tensor(math.pi) * progress))
            # Anneal from max to learned temperature
            temps = self.min_temperature + (self.max_temperature - self.min_temperature) * cos_factor
            # Weight with learned temperature
            temps = 0.5 * temps + 0.5 * base_temp
            temps = temps.clamp(self.min_temperature, self.max_temperature)
            
        elif self.schedule == "adaptive":
            # Adaptive: adjust based on calibration error
            # High error → higher temperature (more uncertain)
            # Low error → lower temperature (more confident)
            error_factor = self.calibration_errors.clamp(0, 1)
            adaptive_adjustment = 1.0 + error_factor * (self.max_temperature / self.init_temperature - 1)
            temps = (base_temp * adaptive_adjustment).clamp(self.min_temperature, self.max_temperature)
        else:
            temps = base_temp.clamp(self.min_temperature, self.max_temperature)
        
        return temps
    
    def update_schedule(self, epoch: int, total_epochs: int, warmup_ratio: float = 0.1):
        """Update schedule parameters (call at start of each epoch)."""
        self.current_epoch.fill_(epoch)
        self.total_epochs.fill_(total_epochs)
        
        # Warmup progress
        warmup_epochs = int(total_epochs * warmup_ratio)
        if epoch < warmup_epochs:
            self.warmup_progress.fill_(epoch / max(warmup_epochs, 1))
        else:
            self.warmup_progress.fill_(1.0)
    
    @torch.no_grad()
    def update_calibration(self, concept_idx: int, error: float):
        """Update calibration error for adaptive schedule (EMA)."""
        current = self.calibration_errors[concept_idx]
        decay = self.calibration_ema_decay
        self.calibration_errors[concept_idx] = decay * current + (1 - decay) * error
    
    def forward(self, logits: torch.Tensor, concept_idx: int) -> torch.Tensor:
        """Apply temperature scaling to concept logits."""
        temp = self.get_temperatures()[concept_idx]
        return logits / temp.clamp(min=self.min_temperature)
    
    def extra_repr(self) -> str:
        temps = self.get_temperatures()
        return f"schedule={self.schedule}, temps={temps.detach().cpu().numpy().round(3)}"


class ConceptEncoder(nn.Module):
    """
    Encodes embeddings to a single clinical concept.
    
    Uses residual connections and layer normalization for stability.
    NEW: Optional patient-level context conditioning.
    """
    
    def __init__(
        self,
        in_dim: int,
        concept_name: str,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        use_patient_context: bool = False,
        patient_dim: int = 128,
    ):
        super().__init__()
        self.concept_name = concept_name
        self.use_patient_context = use_patient_context
        
        # Patient context projection (NEW)
        if use_patient_context:
            self.patient_proj = nn.Linear(patient_dim, hidden_dim)
            encoder_in_dim = in_dim + hidden_dim
        else:
            self.patient_proj = None
            encoder_in_dim = in_dim
        
        self.encoder = nn.Sequential(
            nn.Linear(encoder_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        
        # Initialize final layer with small weights for stable training
        nn.init.xavier_uniform_(self.encoder[-1].weight, gain=0.1)
        nn.init.zeros_(self.encoder[-1].bias)
    
    def forward(
        self,
        x: torch.Tensor,
        patient_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (N, in_dim) input features
            patient_context: (patient_dim,) patient-level embedding (optional)
            
        Returns:
            (N, 1) concept logits (NOT probabilities)
        """
        if self.use_patient_context and patient_context is not None:
            # Expand patient context to match batch size
            patient_feat = self.patient_proj(patient_context)
            if patient_feat.dim() == 1:
                patient_feat = patient_feat.unsqueeze(0).expand(x.size(0), -1)
            x = torch.cat([x, patient_feat], dim=-1)
        
        return self.encoder(x)
    
    def get_probability(
        self,
        x: torch.Tensor,
        patient_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Get concept probability after sigmoid."""
        return torch.sigmoid(self.forward(x, patient_context))


class ClinicalLogicLayer(nn.Module):
    """
    Differentiable clinical logic layer using fuzzy T-norms.
    
    Implements the ABCD rule for melanoma detection:
    - Asymmetry
    - Border irregularity
    - Color variation
    - Diameter > 6mm
    - Ugliness (deviation from neighbors)
    
    Rule: Malignancy = Ugliness AND (Asymmetry OR Border OR Color)
    
    This enforces clinical reasoning: a lesion must be an outlier
    AND have suspicious morphological features.
    
    FIX: Added entropy regularization to prevent concept weight collapse.
    """
    
    def __init__(
        self,
        logic_type: str = "product_tnorm",
        temperature: float = 1.0,
        min_weight: float = 0.05,  # NEW: Minimum weight per concept
    ):
        """
        Args:
            logic_type: Type of fuzzy logic ("product_tnorm", "godel_tnorm", "lukasiewicz")
            temperature: Temperature for soft logic operations
            min_weight: Minimum weight constraint to prevent collapse
        """
        super().__init__()
        self.logic_type = logic_type
        self.temperature = temperature
        self.min_weight = min_weight
        
        # Learnable concept importance weights
        # These learn how much each concept contributes to final prediction
        self.concept_weights = nn.Parameter(torch.ones(5))  # A, B, C, D, U
    
    def get_constrained_weights(self) -> torch.Tensor:
        """
        Get softmax weights with minimum constraint to prevent collapse.
        
        Uses a combination of softmax and floor to ensure minimum participation.
        """
        # Softmax for base weights
        raw_weights = F.softmax(self.concept_weights / self.temperature, dim=0)
        
        # Apply minimum constraint: each concept gets at least min_weight
        # Redistribute remaining (1 - 5*min_weight) according to softmax
        num_concepts = len(self.concept_weights)
        floor = self.min_weight
        ceiling = 1.0 - (num_concepts - 1) * floor
        
        # Scale softmax to remaining range and add floor
        scaled_weights = floor + raw_weights * (1.0 - num_concepts * floor)
        
        # Clamp to valid range
        return scaled_weights.clamp(floor, ceiling)
        
    def forward(self, concepts: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Apply clinical logic rules.
        
        Args:
            concepts: Dictionary of concept probabilities
            
        Returns:
            (N,) malignancy probability
        """
        # Extract and weight concepts with minimum constraint
        weights = self.get_constrained_weights()
        
        asymmetry = concepts["asymmetry"].squeeze(-1)
        border = concepts["border"].squeeze(-1)
        color = concepts["color"].squeeze(-1)
        diameter = concepts["diameter"].squeeze(-1)
        ugliness = concepts["ugliness"].squeeze(-1)
        
        # Weighted morphological features
        weighted_asymmetry = asymmetry * weights[0]
        weighted_border = border * weights[1]
        weighted_color = color * weights[2]
        weighted_diameter = diameter * weights[3]
        weighted_ugliness = ugliness * weights[4]
        
        # OR operation for morphological features
        if self.logic_type == "product_tnorm":
            # Probabilistic OR: P(A ∨ B) = P(A) + P(B) - P(A)*P(B)
            morph_ab = weighted_asymmetry + weighted_border - weighted_asymmetry * weighted_border
            morph_abc = morph_ab + weighted_color - morph_ab * weighted_color
            morphology = morph_abc + weighted_diameter - morph_abc * weighted_diameter
            
            # AND using product T-norm
            malignancy = weighted_ugliness * morphology
            
        elif self.logic_type == "godel_tnorm":
            # OR using max
            morphology = torch.maximum(
                weighted_asymmetry,
                torch.maximum(
                    weighted_border,
                    torch.maximum(weighted_color, weighted_diameter)
                )
            )
            # AND using min (Gödel T-norm)
            malignancy = torch.minimum(weighted_ugliness, morphology)
            
        elif self.logic_type == "lukasiewicz":
            # Lukasiewicz T-norm: max(0, a + b - 1)
            morphology = torch.maximum(
                weighted_asymmetry,
                torch.maximum(
                    weighted_border,
                    torch.maximum(weighted_color, weighted_diameter)
                )
            )
            malignancy = F.relu(weighted_ugliness + morphology - 1)
            
        else:
            raise ValueError(f"Unknown logic type: {self.logic_type}")
        
        return malignancy.clamp(1e-7, 1 - 1e-7)
    
    def get_concept_importance(self) -> Dict[str, float]:
        """Get learned concept importance weights."""
        weights = self.get_constrained_weights()
        names = ["asymmetry", "border", "color", "diameter", "ugliness"]
        return {name: weights[i].item() for i, name in enumerate(names)}
    
    def get_weight_entropy(self) -> torch.Tensor:
        """
        Compute entropy of concept weights for regularization.
        
        High entropy = uniform weights (good)
        Low entropy = collapsed to single concept (bad)
        """
        weights = self.get_constrained_weights()
        entropy = -(weights * (weights + 1e-8).log()).sum()
        max_entropy = math.log(len(self.concept_weights))
        return entropy / max_entropy  # Normalized to [0, 1]


class PureConceptBottleneck(nn.Module):
    """
    Pure Concept Bottleneck Model for interpretable skin cancer detection.
    
    CRITICAL DESIGN DECISION: No MLP bypass.
    All predictions MUST flow through interpretable clinical concepts.
    
    This ensures:
    1. Full interpretability - every prediction is explainable
    2. Concept intervention - clinicians can override concept values
    3. Trust calibration - model can only use clinically meaningful features
    
    Novel Features:
    - Learnable per-concept temperature scaling
    - Temperature scheduling (warmup, cosine, adaptive)
    - Calibration-aware temperature adjustment
    - Patient embedding conditioning (NEW)
    - Orthogonality regularization (NEW)
    - Constrained concept weights (NEW)
    """
    
    CONCEPT_NAMES = ["asymmetry", "border", "color", "diameter", "ugliness"]
    
    def __init__(
        self,
        in_dim: int,
        deviation_dim: int,
        hidden_dim: int = 64,
        logic_type: str = "product_tnorm",
        dropout: float = 0.1,
        use_residual_concepts: bool = True,
        # Temperature scheduling parameters
        init_temperature: float = 1.0,
        min_temperature: float = 0.1,
        max_temperature: float = 5.0,
        temperature_schedule: str = "learnable",
        # NEW: Patient context conditioning
        use_patient_context: bool = True,
        patient_dim: int = 128,
        # NEW: Concept list from config (fixes coupling)
        concept_names: Optional[List[str]] = None,
    ):
        """
        Args:
            in_dim: Input embedding dimension
            deviation_dim: Deviation vector dimension (for ugliness)
            hidden_dim: Hidden dimension in concept encoders
            logic_type: Type of fuzzy logic operations
            dropout: Dropout rate
            use_residual_concepts: Add residual connection in concept encoders
            init_temperature: Initial temperature for concept scaling
            min_temperature: Minimum temperature bound
            max_temperature: Maximum temperature bound
            temperature_schedule: Schedule type: 'learnable', 'warmup', 'cosine', 'adaptive'
            use_patient_context: Condition concepts on patient embedding (NEW)
            patient_dim: Dimension of patient embedding (NEW)
            concept_names: List of concept names (NEW - fixes coupling)
        """
        super().__init__()
        
        self.in_dim = in_dim
        self.deviation_dim = deviation_dim
        self.use_residual_concepts = use_residual_concepts
        self.use_patient_context = use_patient_context
        self.patient_dim = patient_dim
        
        # Use provided concept names or default (fixes coupling issue)
        if concept_names is not None:
            self.CONCEPT_NAMES = concept_names
        
        # ABCD concept encoders (from node embeddings) with patient conditioning
        self.asymmetry_encoder = ConceptEncoder(
            in_dim, "asymmetry", hidden_dim, dropout,
            use_patient_context=use_patient_context, patient_dim=patient_dim
        )
        self.border_encoder = ConceptEncoder(
            in_dim, "border", hidden_dim, dropout,
            use_patient_context=use_patient_context, patient_dim=patient_dim
        )
        self.color_encoder = ConceptEncoder(
            in_dim, "color", hidden_dim, dropout,
            use_patient_context=use_patient_context, patient_dim=patient_dim
        )
        self.diameter_encoder = ConceptEncoder(
            in_dim, "diameter", hidden_dim, dropout,
            use_patient_context=use_patient_context, patient_dim=patient_dim
        )
        
        # Ugliness encoder (from deviation vectors) - also with patient context
        self.ugliness_encoder = ConceptEncoder(
            deviation_dim, "ugliness", hidden_dim, dropout,
            use_patient_context=use_patient_context, patient_dim=patient_dim
        )
        
        # Clinical logic layer with constrained weights
        self.logic_layer = ClinicalLogicLayer(logic_type, min_weight=0.05)
        
        # Learnable temperature module with scheduling support
        self.temperature_module = LearnableTemperature(
            num_concepts=len(self.CONCEPT_NAMES),
            init_temperature=init_temperature,
            min_temperature=min_temperature,
            max_temperature=max_temperature,
            schedule=temperature_schedule,
        )
        
        # Concept name to index mapping
        self._concept_idx = {name: i for i, name in enumerate(self.CONCEPT_NAMES)}
    
    def update_temperature_schedule(self, epoch: int, total_epochs: int, warmup_ratio: float = 0.1):
        """Update temperature schedule (call at start of each epoch)."""
        self.temperature_module.update_schedule(epoch, total_epochs, warmup_ratio)
    
    def update_calibration_error(self, concept_name: str, error: float):
        """Update calibration error for adaptive temperature scheduling."""
        if concept_name in self._concept_idx:
            self.temperature_module.update_calibration(self._concept_idx[concept_name], error)
    
    def get_temperatures(self) -> Dict[str, float]:
        """Get current temperature values for all concepts."""
        temps = self.temperature_module.get_temperatures()
        return {name: temps[i].item() for i, name in enumerate(self.CONCEPT_NAMES)}
    
    def compute_orthogonality_loss(self, concepts: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Compute orthogonality loss to encourage decorrelated concepts.
        
        This is STRONGER than correlation-based diversity loss and
        prevents concept collapse more effectively.
        
        Returns:
            Scalar orthogonality loss (0 = perfectly orthogonal)
        """
        # Stack all concept predictions: (N, num_concepts)
        concept_list = [c.squeeze(-1) for c in concepts.values()]
        if len(concept_list) < 2:
            return torch.tensor(0.0, device=concept_list[0].device)
        
        C = torch.stack(concept_list, dim=1)  # (N, num_concepts)
        
        # Center concepts
        C_centered = C - C.mean(dim=0, keepdim=True)
        
        # Compute Gram matrix (concept covariance)
        gram = torch.mm(C_centered.t(), C_centered) / C.size(0)
        
        # We want off-diagonal elements to be zero (orthogonal)
        # Identity matrix has 1s on diagonal (self-correlation is expected)
        identity = torch.eye(gram.size(0), device=gram.device)
        
        # Penalize off-diagonal correlations
        off_diag_loss = (gram - identity).pow(2).sum() / (gram.size(0) * (gram.size(0) - 1))
        
        return off_diag_loss
    
    def forward(
        self,
        node_embeddings: torch.Tensor,
        deviation: torch.Tensor,
        concept_interventions: Optional[Dict[str, torch.Tensor]] = None,
        patient_embedding: Optional[torch.Tensor] = None,
        return_orthogonality_loss: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass through pure concept bottleneck.
        
        Args:
            node_embeddings: (N, in_dim) from graph encoder
            deviation: (N, deviation_dim) ugliness vectors
            concept_interventions: Optional dict to override concept values
            patient_embedding: (patient_dim,) patient-level context (NEW)
            return_orthogonality_loss: Return orthogonality loss for regularization
            
        Returns:
            prediction: (N,) malignancy probabilities
            concepts: Dictionary of concept probabilities for explanation
            (optional) ortho_loss: Orthogonality regularization loss
        """
        # Compute concept logits with patient conditioning
        concept_logits = {
            "asymmetry": self.asymmetry_encoder(node_embeddings, patient_embedding),
            "border": self.border_encoder(node_embeddings, patient_embedding),
            "color": self.color_encoder(node_embeddings, patient_embedding),
            "diameter": self.diameter_encoder(node_embeddings, patient_embedding),
            "ugliness": self.ugliness_encoder(deviation, patient_embedding),
        }
        
        # Apply learnable temperature scaling and sigmoid
        concepts = {}
        for name, logits in concept_logits.items():
            idx = self._concept_idx[name]
            scaled_logits = self.temperature_module(logits, idx)
            concepts[name] = torch.sigmoid(scaled_logits)
        
        # Apply concept interventions if provided
        if concept_interventions is not None:
            for name, value in concept_interventions.items():
                if name in concepts:
                    concepts[name] = value.unsqueeze(-1) if value.dim() == 1 else value
        
        # Apply clinical logic rules
        prediction = self.logic_layer(concepts)
        
        # Ensure valid probability range
        prediction = prediction.clamp(1e-7, 1 - 1e-7)
        
        if return_orthogonality_loss:
            ortho_loss = self.compute_orthogonality_loss(concepts)
            return prediction, concepts, ortho_loss
        
        return prediction, concepts
    
    def get_explanation(
        self,
        concepts: Dict[str, torch.Tensor],
        threshold: float = 0.5,
        top_k: int = 3,
    ) -> List[str]:
        """
        Generate human-readable explanations from concepts.
        
        Args:
            concepts: Dictionary of concept tensors
            threshold: Threshold for "high" vs "low"
            top_k: Number of top concepts to report
            
        Returns:
            List of explanation strings (one per sample)
        """
        batch_size = next(iter(concepts.values())).size(0)
        explanations = []
        
        importance = self.logic_layer.get_concept_importance()
        
        for i in range(batch_size):
            sample_concepts = []
            for name, value in concepts.items():
                v = value[i].mean().item()
                imp = importance.get(name, 1.0)
                sample_concepts.append((name, v, imp))
            
            # Sort by contribution (value * importance)
            sample_concepts.sort(key=lambda x: x[1] * x[2], reverse=True)
            
            # Generate explanation
            parts = []
            for name, value, imp in sample_concepts[:top_k]:
                if value > threshold:
                    parts.append(f"High {name.capitalize()} ({value:.2f})")
                else:
                    parts.append(f"Low {name.capitalize()} ({value:.2f})")
            
            explanations.append("; ".join(parts))
        
        return explanations
    
    def intervene(
        self,
        node_embeddings: torch.Tensor,
        deviation: torch.Tensor,
        interventions: Dict[str, float],
        patient_embedding: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Perform concept intervention for counterfactual reasoning.
        
        Args:
            node_embeddings: Node features
            deviation: Deviation vectors
            interventions: Dict mapping concept names to override values (0-1)
            patient_embedding: Optional patient context
            
        Returns:
            Intervened predictions and concepts
        """
        # Convert scalar interventions to tensors
        batch_size = node_embeddings.size(0)
        device = node_embeddings.device
        
        concept_interventions = {}
        for name, value in interventions.items():
            concept_interventions[name] = torch.full(
                (batch_size, 1), value, device=device
            )
        
        return self.forward(
            node_embeddings, deviation, concept_interventions, patient_embedding
        )
    
    def get_weight_entropy(self) -> torch.Tensor:
        """Get entropy of concept weights (for regularization monitoring)."""
        return self.logic_layer.get_weight_entropy()
