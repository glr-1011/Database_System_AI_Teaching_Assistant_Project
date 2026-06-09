"""
图神经网络(GNN)模块

提供基于图神经网络的实体嵌入和关系推理功能：
1. GNN模型 - GAT, GCN, RGCN等
2. 实体嵌入 - 使用GNN学习实体表示
3. 关系推理 - 多跳关系推理
4. 知识图谱重建 - 基于GNN重建知识图谱
"""

from .gnn_models import (
    GATLayer,
    GCNLayer,
    RGCNLayer,
    GraphEncoder,
    KnowledgeGraphEncoder
)

from .entity_embedder import (
    GNNEntityEmbedder,
    EntityEmbeddingConfig
)

from .relation_reasoner import (
    GNNRelationReasoner,
    MultiHopReasoner,
    RelationPredictionResult
)

from .kg_reconstructor import (
    KnowledgeGraphReconstructor,
    ReconstructionConfig
)

from .gnn_knowledge_graph import (
    GNNKnowledgeGraph,
    GNNKGConfig
)

from .gnn_integrator import (
    GNNKGIntegrator,
    create_gnn_kg_from_enhanced_kg
)

__all__ = [
    'GATLayer',
    'GCNLayer', 
    'RGCNLayer',
    'GraphEncoder',
    'KnowledgeGraphEncoder',
    'GNNEntityEmbedder',
    'EntityEmbeddingConfig',
    'GNNRelationReasoner',
    'MultiHopReasoner',
    'RelationPredictionResult',
    'KnowledgeGraphReconstructor',
    'ReconstructionConfig',
    'GNNKnowledgeGraph',
    'GNNKGConfig',
    'GNNKGIntegrator',
    'create_gnn_kg_from_enhanced_kg'
]
