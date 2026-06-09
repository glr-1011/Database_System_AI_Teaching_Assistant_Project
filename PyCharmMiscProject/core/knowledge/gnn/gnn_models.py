"""
图神经网络模型定义

包含多种GNN层和编码器：
1. GATLayer - 图注意力网络层
2. GCNLayer - 图卷积网络层
3. RGCNLayer - 关系图卷积网络层
4. GraphEncoder - 通用图编码器
5. KnowledgeGraphEncoder - 知识图谱专用编码器
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict, Union
import logging
import math

logger = logging.getLogger(__name__)


class GATLayer(nn.Module):
    """图注意力网络层 (Graph Attention Network)
    
    使用注意力机制聚合邻居节点信息，能够自动学习邻居节点的重要性权重。
    
    公式: h_i' = σ(Σ_{j∈N(i)} α_{ij} W h_j)
    其中 α_{ij} = softmax(LeakyReLU(a^T[Wh_i || Wh_j]))
    
    Attributes:
        in_features: 输入特征维度
        out_features: 输出特征维度
        n_heads: 注意力头数
        concat: 是否拼接多头输出
        dropout: Dropout比率
        alpha: LeakyReLU负斜率
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        n_heads: int = 8,
        concat: bool = True,
        dropout: float = 0.1,
        alpha: float = 0.2,
        bias: bool = True
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.n_heads = n_heads
        self.concat = concat
        self.dropout = dropout
        self.alpha = alpha
        
        self.out_dim = out_features * n_heads if concat else out_features
        
        self.W = nn.Parameter(torch.zeros(size=(in_features, n_heads * out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        
        self.a = nn.Parameter(torch.zeros(size=(n_heads, 2 * out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        
        if bias and concat:
            self.bias = nn.Parameter(torch.zeros(n_heads * out_features))
        elif bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
        
        self.leakyrelu = nn.LeakyReLU(self.alpha)
        self.dropout_layer = nn.Dropout(self.dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        return_attention: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            x: 节点特征 [num_nodes, in_features]
            adj: 邻接矩阵 [num_nodes, num_nodes] 或边索引 [2, num_edges]
            return_attention: 是否返回注意力权重
            
        Returns:
            输出特征 [num_nodes, out_dim]
            注意力权重 (可选)
        """
        num_nodes = x.size(0)
        
        h = torch.mm(x, self.W).view(num_nodes, self.n_heads, self.out_features)
        
        if adj.dim() == 2 and adj.size(0) == adj.size(1):
            edge_index = self._dense_to_edge_index(adj)
        else:
            edge_index = adj
        
        h_i = h[edge_index[0]]
        h_j = h[edge_index[1]]
        
        e = self._compute_attention_scores(h_i, h_j, edge_index, num_nodes)
        
        h_prime = self._aggregate(h, e, edge_index, num_nodes)
        
        if self.concat:
            h_prime = h_prime.view(num_nodes, self.n_heads * self.out_features)
        else:
            h_prime = h_prime.mean(dim=1)
        
        if self.bias is not None:
            h_prime = h_prime + self.bias
        
        if return_attention:
            return h_prime, e
        return h_prime
    
    def _dense_to_edge_index(self, adj: torch.Tensor) -> torch.Tensor:
        """将密集邻接矩阵转换为边索引"""
        edge_index = adj.nonzero().t()
        return edge_index
    
    def _compute_attention_scores(
        self,
        h_i: torch.Tensor,
        h_j: torch.Tensor,
        edge_index: torch.Tensor,
        num_nodes: int
    ) -> torch.Tensor:
        """计算注意力分数"""
        num_edges = edge_index.size(1)
        
        a_input = torch.cat([h_i, h_j], dim=-1)
        
        e = torch.zeros(num_nodes, self.n_heads, num_nodes, device=h_i.device)
        
        for head in range(self.n_heads):
            scores = torch.matmul(a_input[:, head, :], self.a[head]).squeeze(-1)
            scores = self.leakyrelu(scores)
            e[:, head, edge_index[1]] = scores
        
        e = F.softmax(e, dim=-1)
        e = self.dropout_layer(e)
        
        return e
    
    def _aggregate(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        edge_index: torch.Tensor,
        num_nodes: int
    ) -> torch.Tensor:
        """聚合邻居信息"""
        h_prime = torch.zeros(num_nodes, self.n_heads, self.out_features, device=h.device)
        
        for head in range(self.n_heads):
            h_prime[:, head, :] = torch.matmul(e[:, head, :], h[:, head, :])
        
        return h_prime
    
    def __repr__(self):
        return f'{self.__class__.__name__}({self.in_features} -> {self.out_features}, heads={self.n_heads})'


class GCNLayer(nn.Module):
    """图卷积网络层 (Graph Convolutional Network)
    
    使用谱方法进行图卷积，通过归一化的邻接矩阵传播信息。
    
    公式: H' = σ(D^(-1/2) A D^(-1/2) H W)
    
    Attributes:
        in_features: 输入特征维度
        out_features: 输出特征维度
        bias: 是否使用偏置
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        dropout: float = 0.1
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        """初始化参数"""
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)
    
    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x: 节点特征 [num_nodes, in_features]
            adj: 邻接矩阵 [num_nodes, num_nodes]
            
        Returns:
            输出特征 [num_nodes, out_features]
        """
        adj_norm = self._normalize_adj(adj)
        
        support = torch.mm(x, self.weight)
        output = torch.spmm(adj_norm, support)
        
        if self.bias is not None:
            output = output + self.bias
        
        return output
    
    def _normalize_adj(self, adj: torch.Tensor) -> torch.Tensor:
        """对称归一化邻接矩阵"""
        adj = adj + torch.eye(adj.size(0), device=adj.device)
        
        rowsum = adj.sum(1)
        d_inv_sqrt = torch.pow(rowsum, -0.5)
        d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.
        
        d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
        
        return torch.mm(torch.mm(d_mat_inv_sqrt, adj), d_mat_inv_sqrt)
    
    def __repr__(self):
        return f'{self.__class__.__name__}({self.in_features} -> {self.out_features})'


class RGCNLayer(nn.Module):
    """关系图卷积网络层 (Relational Graph Convolutional Network)
    
    专门用于知识图谱的关系建模，为每种关系类型学习不同的权重。
    
    公式: h_i' = σ(W_0 h_i + Σ_{r∈R} Σ_{j∈N_i^r} (1/c_i^r) W_r h_j)
    
    Attributes:
        in_features: 输入特征维度
        out_features: 输出特征维度
        num_relations: 关系类型数量
        num_bases: 基分解数量（用于参数压缩）
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_relations: int,
        num_bases: Optional[int] = None,
        bias: bool = True,
        dropout: float = 0.1
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_relations = num_relations
        self.num_bases = num_bases if num_bases is not None else num_relations
        self.dropout = dropout
        
        self.weight_self = nn.Parameter(torch.FloatTensor(in_features, out_features))
        
        if self.num_bases < num_relations:
            self.weight = nn.Parameter(torch.FloatTensor(self.num_bases, in_features, out_features))
            self.w_comp = nn.Parameter(torch.FloatTensor(num_relations, self.num_bases))
        else:
            self.weight = nn.Parameter(torch.FloatTensor(num_relations, in_features, out_features))
            self.w_comp = None
        
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        """初始化参数"""
        nn.init.xavier_uniform_(self.weight_self.data, gain=nn.init.calculate_gain('relu'))
        nn.init.xavier_uniform_(self.weight.data, gain=nn.init.calculate_gain('relu'))
        if self.w_comp is not None:
            nn.init.xavier_uniform_(self.w_comp.data, gain=nn.init.calculate_gain('relu'))
        if self.bias is not None:
            self.bias.data.fill_(0)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x: 节点特征 [num_nodes, in_features]
            edge_index: 边索引 [2, num_edges]
            edge_type: 边类型 [num_edges]
            
        Returns:
            输出特征 [num_nodes, out_features]
        """
        num_nodes = x.size(0)
        
        out = torch.mm(x, self.weight_self)
        
        if self.w_comp is not None:
            weight = torch.einsum('rb,bio->rio', self.w_comp, self.weight)
        else:
            weight = self.weight
        
        for rel in range(self.num_relations):
            mask = edge_type == rel
            if mask.sum() == 0:
                continue
            
            rel_edges = edge_index[:, mask]
            
            rel_adj = self._create_rel_adj(rel_edges, num_nodes)
            
            rel_weight = weight[rel]
            rel_support = torch.mm(x, rel_weight)
            rel_out = torch.spmm(rel_adj, rel_support)
            
            out = out + rel_out
        
        if self.bias is not None:
            out = out + self.bias
        
        return out
    
    def _create_rel_adj(self, edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
        """创建关系邻接矩阵"""
        adj = torch.zeros(num_nodes, num_nodes, device=edge_index.device)
        adj[edge_index[0], edge_index[1]] = 1.0 / (edge_index[0].bincount(minlength=num_nodes)[edge_index[0]] + 1e-10)
        return adj
    
    def __repr__(self):
        return f'{self.__class__.__name__}({self.in_features} -> {self.out_features}, relations={self.num_relations})'


class GraphEncoder(nn.Module):
    """通用图编码器
    
    组合多层GNN层，支持多种GNN类型。
    
    Attributes:
        in_features: 输入特征维度
        hidden_features: 隐藏层维度
        out_features: 输出特征维度
        num_layers: GNN层数
        gnn_type: GNN类型 ('gcn', 'gat', 'rgcn')
        dropout: Dropout比率
    """
    
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        num_layers: int = 2,
        gnn_type: str = 'gat',
        num_heads: int = 8,
        num_relations: int = 1,
        dropout: float = 0.1,
        use_residual: bool = True,
        use_layer_norm: bool = True
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.out_features = out_features
        self.num_layers = num_layers
        self.gnn_type = gnn_type
        self.dropout = dropout
        self.use_residual = use_residual
        self.use_layer_norm = use_layer_norm
        
        self.layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList() if use_layer_norm else None
        
        for i in range(num_layers):
            in_dim = in_features if i == 0 else hidden_features
            out_dim = out_features if i == num_layers - 1 else hidden_features
            
            if gnn_type == 'gcn':
                self.layers.append(GCNLayer(in_dim, out_dim, dropout=dropout))
            elif gnn_type == 'gat':
                self.layers.append(GATLayer(
                    in_dim, out_dim // num_heads,
                    n_heads=num_heads,
                    concat=True if i < num_layers - 1 else False,
                    dropout=dropout
                ))
            elif gnn_type == 'rgcn':
                self.layers.append(RGCNLayer(
                    in_dim, out_dim,
                    num_relations=num_relations,
                    dropout=dropout
                ))
            
            if use_layer_norm and i < num_layers - 1:
                self.layer_norms.append(nn.LayerNorm(out_dim))
        
        self.dropout_layer = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        edge_type: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: 节点特征 [num_nodes, in_features]
            adj: 邻接矩阵或边索引
            edge_type: 边类型（RGCN需要）
            
        Returns:
            节点嵌入 [num_nodes, out_features]
        """
        h = x
        
        for i, layer in enumerate(self.layers):
            identity = h
            
            if self.gnn_type == 'rgcn' and edge_type is not None:
                h = layer(h, adj, edge_type)
            else:
                h = layer(h, adj)
            
            if i < self.num_layers - 1:
                h = F.relu(h)
                h = self.dropout_layer(h)
                
                if self.use_layer_norm and self.layer_norms is not None:
                    h = self.layer_norms[i](h)
                
                if self.use_residual and identity.size(-1) == h.size(-1):
                    h = h + identity
        
        return h


class KnowledgeGraphEncoder(nn.Module):
    """知识图谱专用编码器
    
    专门为知识图谱设计的编码器，结合实体嵌入、关系嵌入和图结构信息。
    
    特性：
    1. 实体特征编码
    2. 关系感知的消息传递
    3. 多跳关系推理
    4. 实体-关系联合嵌入
    
    Attributes:
        num_entities: 实体数量
        num_relations: 关系数量
        embedding_dim: 嵌入维度
        hidden_dim: 隐藏层维度
        num_layers: GNN层数
    """
    
    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        embedding_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 3,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_entity_features: bool = True,
        entity_feature_dim: Optional[int] = None
    ):
        super().__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.entity_embeddings = nn.Embedding(num_entities, embedding_dim)
        self.relation_embeddings = nn.Embedding(num_relations, embedding_dim)
        
        if use_entity_features and entity_feature_dim is not None:
            self.entity_feature_proj = nn.Linear(entity_feature_dim, embedding_dim)
        else:
            self.entity_feature_proj = None
        
        self.input_proj = nn.Linear(embedding_dim, hidden_dim)
        
        self.gnn_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        
        for i in range(num_layers):
            self.gnn_layers.append(RGCNLayer(
                hidden_dim, hidden_dim,
                num_relations=num_relations,
                dropout=dropout
            ))
            self.layer_norms.append(nn.LayerNorm(hidden_dim))
        
        self.output_proj = nn.Linear(hidden_dim, embedding_dim)
        
        self.dropout = nn.Dropout(dropout)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        """初始化参数"""
        nn.init.xavier_uniform_(self.entity_embeddings.weight.data)
        nn.init.xavier_uniform_(self.relation_embeddings.weight.data)
    
    def forward(
        self,
        entity_ids: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        entity_features: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            entity_ids: 实体ID [num_nodes]
            edge_index: 边索引 [2, num_edges]
            edge_type: 边类型 [num_edges]
            entity_features: 实体特征 [num_nodes, entity_feature_dim]
            
        Returns:
            entity_embeddings: 实体嵌入 [num_nodes, embedding_dim]
            relation_embeddings: 关系嵌入 [num_relations, embedding_dim]
        """
        h = self.entity_embeddings(entity_ids)
        
        if entity_features is not None and self.entity_feature_proj is not None:
            h = h + self.entity_feature_proj(entity_features)
        
        h = self.input_proj(h)
        
        for i, (gnn_layer, layer_norm) in enumerate(zip(self.gnn_layers, self.layer_norms)):
            identity = h
            h = gnn_layer(h, edge_index, edge_type)
            h = layer_norm(h)
            h = F.relu(h)
            h = self.dropout(h)
            h = h + identity
        
        entity_emb = self.output_proj(h)
        relation_emb = self.relation_embeddings.weight
        
        return entity_emb, relation_emb
    
    def get_entity_embedding(self, entity_id: int) -> torch.Tensor:
        """获取单个实体的嵌入"""
        return self.entity_embeddings(torch.tensor([entity_id]))
    
    def get_relation_embedding(self, relation_id: int) -> torch.Tensor:
        """获取单个关系的嵌入"""
        return self.relation_embeddings(torch.tensor([relation_id]))
    
    def compute_triple_score(
        self,
        head_emb: torch.Tensor,
        relation_emb: torch.Tensor,
        tail_emb: torch.Tensor,
        scoring_func: str = 'distmult'
    ) -> torch.Tensor:
        """计算三元组得分
        
        Args:
            head_emb: 头实体嵌入
            relation_emb: 关系嵌入
            tail_emb: 尾实体嵌入
            scoring_func: 评分函数 ('distmult', 'transe', 'complex')
            
        Returns:
            三元组得分
        """
        if scoring_func == 'distmult':
            score = torch.sum(head_emb * relation_emb * tail_emb, dim=-1)
        elif scoring_func == 'transe':
            score = -torch.norm(head_emb + relation_emb - tail_emb, p=2, dim=-1)
        elif scoring_func == 'complex':
            re_head, im_head = torch.chunk(head_emb, 2, dim=-1)
            re_rel, im_rel = torch.chunk(relation_emb, 2, dim=-1)
            re_tail, im_tail = torch.chunk(tail_emb, 2, dim=-1)
            
            re_score = re_head * re_rel - im_head * im_rel
            im_score = re_head * im_rel + im_head * re_rel
            score = torch.sum(re_score * re_tail + im_score * im_tail, dim=-1)
        else:
            raise ValueError(f"Unknown scoring function: {scoring_func}")
        
        return score
