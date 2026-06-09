"""
高级融合模块

提供多种结果融合方法，包括：
1. Reciprocal Rank Fusion (RRF)
2. 加权融合（支持动态权重）
3. 置信度加权融合
4. 学习排序融合
"""

import numpy as np
from typing import List, Dict, Optional, Callable, Any
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class FusionMethod(Enum):
    """融合方法枚举"""
    WEIGHTED = "weighted"           # 加权融合
    RRF = "rrf"                     # Reciprocal Rank Fusion
    CONFIDENCE = "confidence"       # 置信度加权
    BORDA = "borda"                 # Borda计数
    CONDORCET = "condorcet"         # Condorcet方法


@dataclass
class FusionConfig:
    """融合配置"""
    method: FusionMethod = FusionMethod.RRF
    rrf_k: int = 60                 # RRF常数
    min_confidence: float = 0.3     # 最小置信度阈值
    diversity_weight: float = 0.2   # 多样性权重
    use_source_weights: bool = True  # 是否使用源权重


class ReciprocalRankFusion:
    """Reciprocal Rank Fusion实现
    
    RRF不需要分数归一化，直接使用排名进行融合。
    公式: score = sum(1 / (k + rank)) for each source
    
    优点：
    - 不需要分数归一化
    - 对异常值鲁棒
    - 实现简单高效
    """
    
    def __init__(self, k: int = 60):
        """初始化RRF
        
        Args:
            k: RRF常数，通常取60
        """
        self.k = k
    
    def fuse(self, source_results: Dict[str, List[Dict]]) -> List[Dict]:
        """融合多个源的结果
        
        Args:
            source_results: 各源的结果字典 {source: [results]}
            
        Returns:
            融合后的结果列表
        """
        # 收集所有结果及其排名
        result_scores: Dict[str, Dict] = {}
        
        for source, results in source_results.items():
            for rank, result in enumerate(results, start=1):
                content = result.get('content', '')
                content_key = content[:200].strip()  # 使用前200字符作为键
                
                if content_key not in result_scores:
                    result_scores[content_key] = {
                        'result': result,
                        'ranks': {},
                        'sources': set()
                    }
                
                result_scores[content_key]['ranks'][source] = rank
                result_scores[content_key]['sources'].add(source)
        
        # 计算RRF分数
        fused_results = []
        for content_key, data in result_scores.items():
            rrf_score = 0.0
            for source, rank in data['ranks'].items():
                rrf_score += 1.0 / (self.k + rank)
            
            result = data['result'].copy()
            result['rrf_score'] = rrf_score
            result['fusion_score'] = rrf_score
            result['sources'] = list(data['sources'])
            fused_results.append(result)
        
        # 按RRF分数排序
        fused_results.sort(key=lambda x: x['rrf_score'], reverse=True)
        min_fusion_score = 0.4  # Minimum acceptable fusion score
        fused_results = [r for r in fused_results if r.get('fusion_score', 0) >= min_fusion_score]
        
        return fused_results


class WeightedFusion:
    """加权融合实现
    
    支持动态权重调整和基于历史表现的权重优化。
    """
    
    def __init__(self, source_weights: Optional[Dict[str, float]] = None,
                 adaptive: bool = True):
        """初始化加权融合
        
        Args:
            source_weights: 源权重字典
            adaptive: 是否使用自适应权重
        """
        self.source_weights = source_weights or {
            'vector': 0.4,
            'structured': 0.2,
            'sql': 0.2,
            'knowledge_graph': 0.2
        }
        self.adaptive = adaptive
        self.performance_history: Dict[str, List[float]] = {
            source: [] for source in self.source_weights.keys()
        }
    
    def fuse(self, source_results: Dict[str, List[Dict]], 
             normalized_scores: Dict[str, List[float]]) -> List[Dict]:
        """融合多个源的结果
        
        Args:
            source_results: 各源的结果字典
            normalized_scores: 各源的归一化分数字典
            
        Returns:
            融合后的结果列表
        """
        # 更新权重（如果启用自适应）
        if self.adaptive:
            self._update_weights()
        
        # 收集所有结果
        result_scores: Dict[str, Dict] = {}
        
        for source, results in source_results.items():
            weight = self.source_weights.get(source, 0.25)
            scores = normalized_scores.get(source, [])
            
            for i, result in enumerate(results):
                content = result.get('content', '')
                content_key = content[:200].strip()
                
                normalized_score = scores[i] if i < len(scores) else 0.5
                weighted_score = normalized_score * weight
                
                if content_key not in result_scores:
                    result_scores[content_key] = {
                        'result': result,
                        'total_score': 0.0,
                        'sources': [],
                        'source_scores': {}
                    }
                
                result_scores[content_key]['total_score'] += weighted_score
                result_scores[content_key]['sources'].append(source)
                result_scores[content_key]['source_scores'][source] = normalized_score
        
        # 构建最终结果
        fused_results = []
        for content_key, data in result_scores.items():
            result = data['result'].copy()
            result['fusion_score'] = data['total_score']
            result['sources'] = data['sources']
            result['source_scores'] = data['source_scores']
            fused_results.append(result)
        
        # 按融合分数排序
        fused_results.sort(key=lambda x: x['fusion_score'], reverse=True)
        min_fusion_score = 0.4  # Minimum acceptable fusion score
        fused_results = [r for r in fused_results if r.get('fusion_score', 0) >= min_fusion_score]
        
        return fused_results
    
    def _update_weights(self):
        """基于历史表现更新权重"""
        # 根据各源的历史表现调整权重
        total_performance = {}
        
        for source, performances in self.performance_history.items():
            if performances:
                # 使用最近10次表现的平均值
                recent_performances = performances[-10:]
                total_performance[source] = np.mean(recent_performances)
            else:
                total_performance[source] = 0.5
        
        # 归一化权重
        total = sum(total_performance.values())
        if total > 0:
            for source in self.source_weights:
                self.source_weights[source] = total_performance[source] / total
    
    def update_performance(self, source: str, performance: float):
        """更新源的表现记录
        
        Args:
            source: 源名称
            performance: 表现分数（0-1）
        """
        if source in self.performance_history:
            self.performance_history[source].append(performance)
            # 保持最近100条记录
            if len(self.performance_history[source]) > 100:
                self.performance_history[source] = self.performance_history[source][-100:]


class ConfidenceWeightedFusion:
    """置信度加权融合
    
    根据检索结果的置信度动态调整权重。
    """
    
    def __init__(self, base_weights: Optional[Dict[str, float]] = None):
        """初始化置信度加权融合
        
        Args:
            base_weights: 基础权重
        """
        self.base_weights = base_weights or {
            'vector': 0.4,
            'structured': 0.2,
            'sql': 0.2,
            'knowledge_graph': 0.2
        }
    
    def fuse(self, source_results: Dict[str, List[Dict]],
             source_confidences: Dict[str, float]) -> List[Dict]:
        """融合结果
        
        Args:
            source_results: 各源的结果
            source_confidences: 各源的置信度
            
        Returns:
            融合后的结果
        """
        # 计算动态权重
        dynamic_weights = {}
        total_confidence = sum(source_confidences.values())
        
        if total_confidence == 0:
            dynamic_weights = self.base_weights.copy()
        else:
            for source, base_weight in self.base_weights.items():
                confidence = source_confidences.get(source, 0.5)
                # 动态权重 = 基础权重 * 置信度 / 平均置信度
                dynamic_weights[source] = base_weight * confidence / (total_confidence / len(self.base_weights))
        
        # 归一化权重
        total_weight = sum(dynamic_weights.values())
        if total_weight > 0:
            dynamic_weights = {k: v / total_weight for k, v in dynamic_weights.items()}
        
        # 融合结果
        result_scores: Dict[str, Dict] = {}
        
        for source, results in source_results.items():
            weight = dynamic_weights.get(source, 0.25)
            
            for result in results:
                content = result.get('content', '')
                content_key = content[:200].strip()
                score = result.get('score', 0.5)
                
                weighted_score = score * weight
                
                if content_key not in result_scores:
                    result_scores[content_key] = {
                        'result': result,
                        'total_score': 0.0,
                        'sources': [],
                        'confidence_weight': 0.0
                    }
                
                result_scores[content_key]['total_score'] += weighted_score
                result_scores[content_key]['sources'].append(source)
                result_scores[content_key]['confidence_weight'] += weight
        
        # 构建结果
        fused_results = []
        for content_key, data in result_scores.items():
            result = data['result'].copy()
            result['fusion_score'] = data['total_score']
            result['sources'] = data['sources']
            result['confidence_weight'] = data['confidence_weight']
            fused_results.append(result)
        
        fused_results.sort(key=lambda x: x['fusion_score'], reverse=True)
        return fused_results


class AdvancedFusionEngine:
    """高级融合引擎
    
    整合多种融合方法，提供统一的融合接口。
    """
    
    def __init__(self, config: Optional[FusionConfig] = None):
        """初始化融合引擎
        
        Args:
            config: 融合配置
        """
        self.config = config or FusionConfig()
        
        # 初始化各种融合器
        self.rrf_fusion = ReciprocalRankFusion(k=self.config.rrf_k)
        self.weighted_fusion = WeightedFusion(adaptive=True)
        self.confidence_fusion = ConfidenceWeightedFusion()
    
    def fuse(self, source_results: Dict[str, List[Dict]],
             normalized_scores: Optional[Dict[str, List[float]]] = None,
             source_confidences: Optional[Dict[str, float]] = None) -> List[Dict]:
        """执行融合
        
        Args:
            source_results: 各源的结果
            normalized_scores: 归一化分数（用于加权融合）
            source_confidences: 各源置信度（用于置信度加权）
            
        Returns:
            融合后的结果
        """
        if self.config.method == FusionMethod.RRF:
            return self.rrf_fusion.fuse(source_results)
        
        elif self.config.method == FusionMethod.WEIGHTED:
            if normalized_scores is None:
                # 如果没有提供归一化分数，使用原始分数
                normalized_scores = {
                    source: [r.get('score', 0.5) for r in results]
                    for source, results in source_results.items()
                }
            return self.weighted_fusion.fuse(source_results, normalized_scores)
        
        elif self.config.method == FusionMethod.CONFIDENCE:
            if source_confidences is None:
                source_confidences = {source: 0.5 for source in source_results.keys()}
            return self.confidence_fusion.fuse(source_results, source_confidences)
        
        elif self.config.method == FusionMethod.BORDA:
            return self._borda_fuse(source_results)
        
        else:
            # 默认使用RRF
            return self.rrf_fusion.fuse(source_results)
    
    def _borda_fuse(self, source_results: Dict[str, List[Dict]]) -> List[Dict]:
        """Borda计数融合
        
        为每个结果分配基于排名的分数，然后求和。
        
        Args:
            source_results: 各源的结果
            
        Returns:
            融合后的结果
        """
        result_scores: Dict[str, Dict] = {}
        
        for source, results in source_results.items():
            n = len(results)
            for rank, result in enumerate(results, start=1):
                content = result.get('content', '')
                content_key = content[:200].strip()
                
                # Borda分数: n - rank
                borda_score = n - rank
                
                if content_key not in result_scores:
                    result_scores[content_key] = {
                        'result': result,
                        'borda_score': 0,
                        'sources': []
                    }
                
                result_scores[content_key]['borda_score'] += borda_score
                result_scores[content_key]['sources'].append(source)
        
        # 构建结果
        fused_results = []
        for content_key, data in result_scores.items():
            result = data['result'].copy()
            result['fusion_score'] = data['borda_score']
            result['sources'] = data['sources']
            fused_results.append(result)
        
        fused_results.sort(key=lambda x: x['fusion_score'], reverse=True)
        return fused_results
    
    def set_method(self, method: FusionMethod):
        """设置融合方法
        
        Args:
            method: 融合方法
        """
        self.config.method = method


# 便捷函数
def fuse_results(source_results: Dict[str, List[Dict]],
                method: str = "rrf",
                **kwargs) -> List[Dict]:
    """便捷融合函数
    
    Args:
        source_results: 各源的结果
        method: 融合方法名称
        **kwargs: 额外参数
        
    Returns:
        融合后的结果
    """
    method_map = {
        "rrf": FusionMethod.RRF,
        "weighted": FusionMethod.WEIGHTED,
        "confidence": FusionMethod.CONFIDENCE,
        "borda": FusionMethod.BORDA
    }
    
    fusion_method = method_map.get(method, FusionMethod.RRF)
    config = FusionConfig(method=fusion_method)
    engine = AdvancedFusionEngine(config)
    
    return engine.fuse(source_results, **kwargs)


if __name__ == "__main__":
    # 测试代码
    print("=" * 80)
    print("高级融合模块测试")
    print("=" * 80)
    
    # 测试数据
    vector_results = [
        {'content': 'SQL基础语法介绍', 'score': 0.9},
        {'content': '数据库索引原理', 'score': 0.8},
        {'content': '事务ACID特性', 'score': 0.7}
    ]
    
    kg_results = [
        {'content': '数据库索引原理', 'score': 0.85},  # 重复
        {'content': 'SQL查询优化技巧', 'score': 0.75},
        {'content': '事务ACID特性', 'score': 0.65}   # 重复
    ]
    
    structured_results = [
        {'content': '数据库设计范式', 'score': 0.8},
        {'content': 'SQL基础语法介绍', 'score': 0.7}  # 重复
    ]
    
    source_results = {
        'vector': vector_results,
        'knowledge_graph': kg_results,
        'structured': structured_results
    }
    
    print("原始结果:")
    for source, results in source_results.items():
        print(f"  {source}: {len(results)}个结果")
    print()
    
    # 测试RRF
    print("1. RRF融合")
    print("-" * 80)
    rrf = ReciprocalRankFusion(k=60)
    rrf_results = rrf.fuse(source_results)
    print(f"融合后: {len(rrf_results)}个结果")
    for i, result in enumerate(rrf_results[:5], 1):
        print(f"  {i}. [{', '.join(result.get('sources', []))}] {result['content'][:30]}... "
              f"(RRF: {result.get('rrf_score', 0):.4f})")
    
    # 测试加权融合
    print("\n2. 加权融合")
    print("-" * 80)
    normalized_scores = {
        'vector': [0.9, 0.8, 0.7],
        'knowledge_graph': [0.85, 0.75, 0.65],
        'structured': [0.8, 0.7]
    }
    weighted = WeightedFusion()
    weighted_results = weighted.fuse(source_results, normalized_scores)
    print(f"融合后: {len(weighted_results)}个结果")
    for i, result in enumerate(weighted_results[:5], 1):
        print(f"  {i}. [{', '.join(result.get('sources', []))}] {result['content'][:30]}... "
              f"(分数: {result.get('fusion_score', 0):.4f})")
    
    # 测试Borda
    print("\n3. Borda融合")
    print("-" * 80)
    engine = AdvancedFusionEngine(FusionConfig(method=FusionMethod.BORDA))
    borda_results = engine.fuse(source_results)
    print(f"融合后: {len(borda_results)}个结果")
    for i, result in enumerate(borda_results[:5], 1):
        print(f"  {i}. [{', '.join(result.get('sources', []))}] {result['content'][:30]}... "
              f"(Borda: {result.get('fusion_score', 0)})")
    
    print("\n" + "=" * 80)
    print("测试完成")
    print("=" * 80)
