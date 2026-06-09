"""
重排序器

使用更精确的模型对检索结果进行重排序，提高结果质量。
"""

import numpy as np
from typing import List, Dict, Any
from sentence_transformers import CrossEncoder

class Reranker:
    """重排序器
    
    使用 Cross-Encoder 模型对检索结果进行重排序。
    """
    
    def __init__(self):
        """初始化重排序器"""
        # 使用中文交叉编码器模型
        try:
            self.model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', max_length=512)
            print("[INFO] 重排序模型加载成功")
        except Exception as e:
            print(f"[ERROR] 重排序模型加载失败: {str(e)}")
            print("[WARN] 将使用默认评分进行排序")
            self.model = None
    
    def rerank(self, query: str, results: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """对检索结果进行重排序
        
        Args:
            query: 查询文本
            results: 原始检索结果
            top_k: 返回结果数量
            
        Returns:
            重排序后的结果
        """
        if not results:
            return []
        
        if not self.model:
            # 如果模型加载失败，使用原始分数排序
            results.sort(key=lambda x: x.get('score', 0), reverse=True)
            return results[:top_k]
        
        try:
            # 准备输入对
            pairs = [(query, self._get_content(result)) for result in results]
            
            # 计算相关性分数
            scores = self.model.predict(pairs)
            
            # 为结果添加重排序分数
            for i, score in enumerate(scores):
                results[i]['rerank_score'] = score
            
            # 按重排序分数排序
            results.sort(key=lambda x: x.get('rerank_score', x.get('score', 0)), reverse=True)
            
            return results[:top_k]
        except Exception as e:
            print(f"重排序失败: {str(e)}")
            # 失败时使用原始分数排序
            results.sort(key=lambda x: x.get('score', 0), reverse=True)
            return results[:top_k]
    
    def _get_content(self, result: Dict[str, Any]) -> str:
        """获取结果的内容
        
        Args:
            result: 检索结果
            
        Returns:
            内容字符串
        """
        content = result.get('content', '')
        metadata = result.get('metadata', {})
        
        # 组合内容和元数据
        parts = [content]
        
        # 添加元数据信息
        if metadata.get('title'):
            parts.append(f"标题: {metadata['title']}")
        if metadata.get('summary'):
            parts.append(f"摘要: {metadata['summary']}")
        if metadata.get('keywords'):
            parts.append(f"关键词: {metadata['keywords']}")
        
        return ' '.join(parts)
