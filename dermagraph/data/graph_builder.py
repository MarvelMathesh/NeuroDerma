"""
Patient Graph Builder
=====================

Constructs heterogeneous graphs from patient lesion data.
Creates spatial edges (k-NN in 3D space) and semantic edges (k-NN in feature space).
"""

import torch
import numpy as np
from typing import Tuple, Optional
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors


class PatientGraphBuilder:
    """
    Builds patient-level graphs from lesion embeddings and positions.
    
    Creates two types of edges:
    1. Spatial edges: Connect lesions based on 3D TBP coordinates
    2. Semantic edges: Connect lesions based on visual/feature similarity
    
    This enables the graph attention to model both local context
    (nearby lesions) and phenotypic context (similar-looking lesions).
    """
    
    def __init__(
        self,
        spatial_k: int = 5,
        semantic_k: int = 5,
        use_self_loops: bool = True,
    ):
        """
        Args:
            spatial_k: Number of spatial neighbors per node
            semantic_k: Number of semantic neighbors per node
            use_self_loops: Whether to include self-loops
        """
        self.spatial_k = spatial_k
        self.semantic_k = semantic_k
        self.use_self_loops = use_self_loops
    
    def build_edges(
        self,
        positions: torch.Tensor,
        features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Build graph edges from positions and features.
        
        Args:
            positions: (N, 3) 3D TBP coordinates
            features: (N, D) node feature vectors
            
        Returns:
            edge_index: (2, E) sparse edge tensor in COO format
        """
        n_nodes = positions.shape[0]
        
        # Handle small graphs
        if n_nodes <= 1:
            if self.use_self_loops:
                return torch.tensor([[0], [0]], dtype=torch.long)
            return torch.empty((2, 0), dtype=torch.long)
        
        # Convert to numpy for scipy operations
        pos_np = positions.numpy() if isinstance(positions, torch.Tensor) else positions
        feat_np = features.numpy() if isinstance(features, torch.Tensor) else features
        
        # Build spatial edges
        spatial_edges = self._build_knn_edges(
            pos_np, 
            k=min(self.spatial_k, n_nodes - 1)
        )
        
        # Build semantic edges  
        semantic_edges = self._build_knn_edges(
            feat_np,
            k=min(self.semantic_k, n_nodes - 1)
        )
        
        # Combine edges
        all_edges = torch.cat([spatial_edges, semantic_edges], dim=1)
        
        # Add self-loops
        if self.use_self_loops:
            self_loops = torch.arange(n_nodes).unsqueeze(0).repeat(2, 1)
            all_edges = torch.cat([all_edges, self_loops], dim=1)
        
        # Remove duplicates
        all_edges = torch.unique(all_edges, dim=1)
        
        return all_edges
    
    def _build_knn_edges(
        self,
        features: np.ndarray,
        k: int,
    ) -> torch.Tensor:
        """
        Build k-NN graph edges.
        
        Args:
            features: (N, D) feature matrix
            k: Number of neighbors
            
        Returns:
            edge_index: (2, N*k) edge tensor
        """
        n_nodes = features.shape[0]
        
        if k <= 0 or n_nodes <= 1:
            return torch.empty((2, 0), dtype=torch.long)
        
        # Handle NaN/Inf in features
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Use sklearn for robust k-NN
        nn = NearestNeighbors(n_neighbors=k + 1, algorithm='auto', metric='euclidean')
        nn.fit(features)
        distances, indices = nn.kneighbors(features)
        
        # Create edge index (excluding self-connections from k-NN result)
        source_nodes = []
        target_nodes = []
        
        for i in range(n_nodes):
            for j in range(1, k + 1):  # Skip index 0 (self)
                if j < len(indices[i]):
                    source_nodes.append(i)
                    target_nodes.append(indices[i][j])
        
        edge_index = torch.tensor([source_nodes, target_nodes], dtype=torch.long)
        
        return edge_index
    
    def build_edges_batched(
        self,
        positions_list: list,
        features_list: list,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build batched graph edges for multiple patients.
        
        Args:
            positions_list: List of (N_i, 3) position tensors
            features_list: List of (N_i, D) feature tensors
            
        Returns:
            edge_index: (2, E_total) combined edge tensor with offset
            batch: (N_total,) batch assignment tensor
        """
        all_edges = []
        batch_indices = []
        offset = 0
        
        for i, (pos, feat) in enumerate(zip(positions_list, features_list)):
            n_nodes = pos.shape[0]
            
            # Build edges for this patient
            edges = self.build_edges(pos, feat)
            
            # Add offset for batching
            edges = edges + offset
            all_edges.append(edges)
            
            # Batch indices
            batch_indices.extend([i] * n_nodes)
            offset += n_nodes
        
        # Combine
        edge_index = torch.cat(all_edges, dim=1) if all_edges else torch.empty((2, 0), dtype=torch.long)
        batch = torch.tensor(batch_indices, dtype=torch.long)
        
        return edge_index, batch


class DynamicGraphBuilder(PatientGraphBuilder):
    """
    Dynamic graph builder that can update edges based on learned embeddings.
    
    Used during training to construct semantic edges from the current
    state of the visual encoder, enabling the graph structure to evolve.
    """
    
    def __init__(self, *args, similarity_threshold: float = 0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.similarity_threshold = similarity_threshold
    
    def build_semantic_edges_from_embeddings(
        self,
        embeddings: torch.Tensor,
        k: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Build semantic edges from neural network embeddings.
        
        Uses cosine similarity for feature matching.
        
        Args:
            embeddings: (N, D) normalized embeddings
            k: Number of neighbors (default: self.semantic_k)
            
        Returns:
            edge_index: (2, E) edge tensor
        """
        k = k or self.semantic_k
        n_nodes = embeddings.shape[0]
        
        if n_nodes <= 1:
            return torch.empty((2, 0), dtype=torch.long)
        
        # Compute cosine similarity
        embeddings = embeddings / (embeddings.norm(dim=1, keepdim=True) + 1e-8)
        similarity = torch.mm(embeddings, embeddings.t())
        
        # Get top-k neighbors (excluding self)
        similarity.fill_diagonal_(-float('inf'))
        _, indices = similarity.topk(min(k, n_nodes - 1), dim=1)
        
        # Build edge index
        source = torch.arange(n_nodes).unsqueeze(1).expand(-1, indices.shape[1])
        edge_index = torch.stack([source.flatten(), indices.flatten()], dim=0)
        
        return edge_index
