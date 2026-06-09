from typing import List, Dict, Optional, Any
import os
import json
from datetime import datetime


class KnowledgeBase:
    """课程专属知识库管理类
    
    负责管理《数据库系统》课程的多模态教学资源，包括：
    - 电子课件
    - 授课视频
    - 精选习题及解答
    - 优秀实验报告
    - 师生问答记录
    """
    
    def __init__(self, db_path: str = "./knowledge_base", collection_name: str = "database_course"):
        self.db_path = db_path
        self.collection_name = collection_name
        self.knowledge_graph = {}
        
        print("[OK] 初始化知识图谱")
        self._load_knowledge_graph()
    
    def _load_knowledge_graph(self):
        """加载知识图谱"""
        graph_path = os.path.join(self.db_path, "knowledge_graph.json")
        if os.path.exists(graph_path):
            with open(graph_path, 'r', encoding='utf-8') as f:
                self.knowledge_graph = json.load(f)
    
    def _save_knowledge_graph(self):
        """保存知识图谱"""
        graph_path = os.path.join(self.db_path, "knowledge_graph.json")
        os.makedirs(os.path.dirname(graph_path), exist_ok=True)
        with open(graph_path, 'w', encoding='utf-8') as f:
            json.dump(self.knowledge_graph, f, ensure_ascii=False, indent=2)
    
    def add_knowledge_node(self, node_id: str, content: str, 
                          metadata: Dict[str, Any], category: str):
        """添加知识节点
        
        Args:
            node_id: 节点唯一标识
            content: 知识内容
            metadata: 元数据（来源、类型、难度等）
            category: 知识类别（课件、习题、实验等）
        """
        if node_id not in self.knowledge_graph:
            self.knowledge_graph[node_id] = {
                'content': content,
                'metadata': metadata,
                'category': category,
                'relations': [],
                'created_at': datetime.now().isoformat(),
                'access_count': 0
            }
        self._save_knowledge_graph()
    
    def add_relation(self, source_id: str, target_id: str, 
                     relation_type: str, weight: float = 1.0):
        """添加知识节点间的关联关系
        
        Args:
            source_id: 源节点ID
            target_id: 目标节点ID
            relation_type: 关系类型（依赖、相关、前置知识等）
            weight: 关系权重
        """
        if source_id in self.knowledge_graph and target_id in self.knowledge_graph:
            relation = {
                'target': target_id,
                'type': relation_type,
                'weight': weight
            }
            if relation not in self.knowledge_graph[source_id]['relations']:
                self.knowledge_graph[source_id]['relations'].append(relation)
            self._save_knowledge_graph()
    
    def get_related_knowledge(self, node_id: str, 
                             relation_type: Optional[str] = None) -> List[Dict]:
        """获取相关知识节点
        
        Args:
            node_id: 节点ID
            relation_type: 关系类型过滤（可选）
        
        Returns:
            相关知识节点列表
        """
        if node_id not in self.knowledge_graph:
            return []
        
        related_nodes = []
        for relation in self.knowledge_graph[node_id]['relations']:
            if relation_type is None or relation['type'] == relation_type:
                target_id = relation['target']
                if target_id in self.knowledge_graph:
                    related_nodes.append({
                        'node_id': target_id,
                        'content': self.knowledge_graph[target_id]['content'],
                        'metadata': self.knowledge_graph[target_id]['metadata'],
                        'relation_weight': relation['weight']
                    })
        
        return related_nodes
    
    def update_access_count(self, node_id: str):
        """更新节点访问次数（用于分析学生高频错误）"""
        if node_id in self.knowledge_graph:
            self.knowledge_graph[node_id]['access_count'] += 1
            self._save_knowledge_graph()
    
    def get_high_frequency_errors(self, top_n: int = 10) -> List[Dict]:
        """获取高频错误知识点
        
        Args:
            top_n: 返回前N个高频错误
        
        Returns:
            高频错误知识点列表
        """
        error_nodes = [
            {
                'node_id': node_id,
                'content': node['content'],
                'access_count': node['access_count'],
                'metadata': node['metadata']
            }
            for node_id, node in self.knowledge_graph.items()
            if node['metadata'].get('type') == 'error' and node['access_count'] > 0
        ]
        
        error_nodes.sort(key=lambda x: x['access_count'], reverse=True)
        return error_nodes[:top_n]
    
    def get_knowledge_by_category(self, category: str) -> List[Dict]:
        """按类别获取知识
        
        Args:
            category: 知识类别
        
        Returns:
            该类别下的所有知识节点
        """
        return [
            {
                'node_id': node_id,
                'content': node['content'],
                'metadata': node['metadata']
            }
            for node_id, node in self.knowledge_graph.items()
            if node['category'] == category
        ]
    
    def get_knowledge_statistics(self) -> Dict[str, Any]:
        """获取知识库统计信息"""
        stats = {
            'total_nodes': len(self.knowledge_graph),
            'categories': {},
            'total_relations': 0
        }
        
        for node in self.knowledge_graph.values():
            category = node['category']
            stats['categories'][category] = stats['categories'].get(category, 0) + 1
            stats['total_relations'] += len(node['relations'])
        
        return stats
    
    def search_knowledge(self, query: str, top_k: int = 5) -> List[Dict]:
        """在知识库中搜索
        
        Args:
            query: 搜索查询
            top_k: 返回结果数量
        
        Returns:
            搜索结果列表
        """
        # 基于知识图谱的简单搜索实现
        results = []
        for node_id, node in self.knowledge_graph.items():
            if query.lower() in node['content'].lower():
                results.append({
                    'content': node['content'],
                    'metadata': node['metadata'],
                    'id': node_id,
                    'distance': 0.0  # 简单匹配，距离设为0
                })
            if len(results) >= top_k:
                break
        return results
    
    def get_prerequisite_knowledge(self, node_id: str) -> List[Dict]:
        """获取前置知识
        
        Args:
            node_id: 节点ID
        
        Returns:
            前置知识节点列表
        """
        return self.get_related_knowledge(node_id, relation_type='prerequisite')
    
    def get_dependent_knowledge(self, node_id: str) -> List[Dict]:
        """获取依赖知识
        
        Args:
            node_id: 节点ID
        
        Returns:
            依赖该节点的知识列表
        """
        dependent_nodes = []
        for node_id_current, node in self.knowledge_graph.items():
            for relation in node['relations']:
                if relation['target'] == node_id and relation['type'] == 'prerequisite':
                    dependent_nodes.append({
                        'node_id': node_id_current,
                        'content': node['content'],
                        'metadata': node['metadata'],
                        'relation_weight': relation['weight']
                    })
        return dependent_nodes
