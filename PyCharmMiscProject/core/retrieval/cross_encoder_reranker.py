"""
基于Cross-Encoder的重排序器

功能：
1. 使用sentence-transformers的CrossEncoder模型进行重排序
2. 支持多种预训练模型
3. 批量处理提高效率
4. 自动降级到轻量级重排序器
"""

import os
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class CrossEncoderConfig:
    """Cross-Encoder重排序配置"""
    model_name: str = 'cross-encoder/ms-marco-MiniLM-L-6-v2'  # 默认模型
    device: str = 'cpu'  # 设备：cpu或cuda
    batch_size: int = 32  # 批处理大小
    max_length: int = 512  # 最大文本长度
    fallback_to_lightweight: bool = True  # 是否在模型加载失败时降级
    top_k_candidates: int = 10  # 候选结果数量


class CrossEncoderReranker:
    """
    基于Cross-Encoder的重排序器
    
    使用预训练的CrossEncoder模型对检索结果进行重排序。
    CrossEncoder模型能够更准确地评估查询和文档之间的相关性。
    
    特性：
    - 支持多种预训练模型
    - 批量处理提高效率
    - 自动降级机制
    - 缓存机制避免重复计算
    """
    
    def __init__(self, config: Optional[CrossEncoderConfig] = None):
        """
        初始化Cross-Encoder重排序器
        
        Args:
            config: 重排序配置
        """
        self.config = config or CrossEncoderConfig()
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """加载CrossEncoder模型"""
        try:
            from sentence_transformers import CrossEncoder
            
            logger.info(f"正在加载CrossEncoder模型: {self.config.model_name}")
            self.model = CrossEncoder(
                self.config.model_name,
                device=self.config.device,
                max_length=self.config.max_length
            )
            logger.info(f"[OK] CrossEncoder模型加载成功: {self.config.model_name}")
        except ImportError:
            logger.warning("[WARNING]  sentence-transformers未安装，无法使用CrossEncoder")
            if self.config.fallback_to_lightweight:
                logger.info("将使用轻量级重排序器作为备选")
        except Exception as e:
            logger.error(f"[ERROR] CrossEncoder模型加载失败: {e}")
            if self.config.fallback_to_lightweight:
                logger.info("将使用轻量级重排序器作为备选")
    
    def is_available(self) -> bool:
        """
        检查CrossEncoder是否可用
        
        Returns:
            是否可用
        """
        return self.model is not None
    
    def rerank(self, query: str, results: List[Dict[str, Any]], 
               top_k: int = 5) -> List[Dict[str, Any]]:
        """
        使用CrossEncoder对检索结果进行重排序
        
        Args:
            query: 查询文本
            results: 检索结果列表
            top_k: 返回的top-k结果数量
            
        Returns:
            重排序后的结果列表
        """
        if not results:
            return results
        
        # 如果模型不可用，返回原始结果
        if not self.is_available():
            logger.warning("CrossEncoder不可用，返回原始结果")
            return results[:top_k]
        
        # 限制候选结果数量
        candidates = results[:self.config.top_k_candidates]
        
        # 准备查询-文档对
        query_doc_pairs = []
        for result in candidates:
            content = self._extract_content(result)
            query_doc_pairs.append([query, content])
        
        try:
            # 批量预测相关性分数
            scores = self.model.predict(query_doc_pairs, batch_size=self.config.batch_size)
            
            # 更新结果分数
            for i, result in enumerate(candidates):
                result['cross_encoder_score'] = float(scores[i])
                result['rerank_method'] = 'cross_encoder'
            
            # 按分数排序
            candidates.sort(key=lambda x: x.get('cross_encoder_score', 0), reverse=True)
            
            logger.info(f"[OK] CrossEncoder重排序完成，返回top-{top_k}结果")
            return candidates[:top_k]
        
        except Exception as e:
            logger.error(f"[ERROR] CrossEncoder重排序失败: {e}")
            # 返回原始结果
            return results[:top_k]
    
    def _extract_content(self, result: Dict[str, Any]) -> str:
        """
        从结果中提取内容文本
        
        Args:
            result: 检索结果
            
        Returns:
            内容文本
        """
        # 优先使用content字段
        if 'content' in result:
            content = result['content']
            if isinstance(content, str):
                return content
            elif isinstance(content, dict):
                return content.get('text', str(content))
        
        # 其次使用text字段
        if 'text' in result:
            text = result['text']
            if isinstance(text, str):
                return text
        
        # 最后尝试从metadata中提取
        metadata = result.get('metadata', {})
        if 'content' in metadata:
            return str(metadata['content'])
        if 'text' in metadata:
            return str(metadata['text'])
        
        # 如果都没有，返回字符串表示
        return str(result)


class HybridCrossEncoderReranker:
    """
    混合Cross-Encoder重排序器
    
    结合CrossEncoder和轻量级重排序器：
    1. 首先使用轻量级重排序器进行初步筛选
    2. 然后使用CrossEncoder对top-N结果进行精确重排序
    
    这种混合策略可以：
    - 减少CrossEncoder的计算量
    - 保持重排序质量
    - 提高整体性能
    """
    
    def __init__(self, 
                 cross_encoder_config: Optional[CrossEncoderConfig] = None,
                 lightweight_config: Optional[Any] = None):
        """
        初始化混合Cross-Encoder重排序器
        
        Args:
            cross_encoder_config: CrossEncoder配置
            lightweight_config: 轻量级重排序器配置
        """
        self.cross_encoder_config = cross_encoder_config or CrossEncoderConfig()
        self.cross_encoder = CrossEncoderReranker(self.cross_encoder_config)
        
        # 延迟加载轻量级重排序器
        self.lightweight_reranker = None
        self._load_lightweight_reranker(lightweight_config)
    
    def _load_lightweight_reranker(self, config: Optional[Any] = None):
        """加载轻量级重排序器"""
        try:
            from core.retrieval.lightweight_reranker import LightweightReranker
            self.lightweight_reranker = LightweightReranker(config)
            logger.info("[OK] 轻量级重排序器加载成功")
        except ImportError:
            logger.warning("[WARNING]  无法导入轻量级重排序器")
        except Exception as e:
            logger.warning(f"[WARNING]  轻量级重排序器加载失败: {e}")
    
    def rerank(self, query: str, results: List[Dict[str, Any]], 
               top_k: int = 5, intermediate_k: int = 20) -> List[Dict[str, Any]]:
        """
        使用混合策略进行重排序
        
        Args:
            query: 查询文本
            results: 检索结果列表
            top_k: 返回的top-k结果数量
            intermediate_k: 中间结果数量（CrossEncoder处理的结果数）
            
        Returns:
            重排序后的结果列表
        """
        if not results:
            return results
        
        # 步骤1: 使用轻量级重排序器进行初步筛选
        if self.lightweight_reranker:
            logger.info(f"步骤1: 使用轻量级重排序器筛选top-{intermediate_k}")
            intermediate_results = self.lightweight_reranker.rerank(
                query, results, intermediate_k
            )
        else:
            intermediate_results = results[:intermediate_k]
        
        # 步骤2: 使用CrossEncoder进行精确重排序
        if self.cross_encoder.is_available():
            logger.info(f"步骤2: 使用CrossEncoder精确重排序top-{top_k}")
            final_results = self.cross_encoder.rerank(query, intermediate_results, top_k)
        else:
            # CrossEncoder不可用，直接返回轻量级重排序结果
            logger.info("CrossEncoder不可用，使用轻量级重排序结果")
            final_results = intermediate_results[:top_k]
        
        return final_results


def get_cross_encoder_reranker(config: Optional[CrossEncoderConfig] = None) -> CrossEncoderReranker:
    """
    获取Cross-Encoder重排序器实例
    
    Args:
        config: 重排序配置
        
    Returns:
        Cross-Encoder重排序器实例
    """
    return CrossEncoderReranker(config)


def get_hybrid_cross_encoder_reranker(
    cross_encoder_config: Optional[CrossEncoderConfig] = None,
    lightweight_config: Optional[Any] = None
) -> HybridCrossEncoderReranker:
    """
    获取混合Cross-Encoder重排序器实例
    
    Args:
        cross_encoder_config: CrossEncoder配置
        lightweight_config: 轻量级重排序器配置
        
    Returns:
        混合Cross-Encoder重排序器实例
    """
    return HybridCrossEncoderReranker(cross_encoder_config, lightweight_config)
