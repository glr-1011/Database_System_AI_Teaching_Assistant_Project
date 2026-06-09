from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
from typing import List, Dict, Any


class DeepReranker:
    """深度重排序器
    
    使用Cross-Encoder模型对检索结果进行精排序
    """
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """初始化深度重排序器
        
        Args:
            model_name: 预训练模型名称
        """
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
    
    def rerank(self, query: str, results: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """对检索结果进行重排序
        
        Args:
            query: 用户查询
            results: 初始检索结果列表
            top_k: 返回的结果数量
            
        Returns:
            重排序后的结果列表
        """
        if not results:
            return []
        
        # 准备输入
        pairs = []
        for result in results:
            # 同时使用原始内容和内容概括
            content = result.get('content', '')
            summary = result.get('metadata', {}).get('content_summary', '')
            combined_text = f"{content} {summary}" if summary else content
            pairs.append([query, combined_text])
        
        # 批量处理
        inputs = self.tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            scores = self.model(**inputs).logits.squeeze()
        
        # 更新结果分数
        for i, score in enumerate(scores):
            results[i]['rerank_score'] = score.item()
        
        # 排序并返回top_k
        results.sort(key=lambda x: x.get('rerank_score', 0.0), reverse=True)
        return results[:top_k]
    
    def calculate_similarity(self, query: str, text: str) -> float:
        """计算查询与文本的相似度
        
        Args:
            query: 用户查询
            text: 文本内容
            
        Returns:
            相似度分数
        """
        inputs = self.tokenizer(
            [[query, text]],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            score = self.model(**inputs).logits.squeeze().item()
        
        return score


def get_deep_reranker(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> DeepReranker:
    """获取深度重排序器实例
    
    Args:
        model_name: 预训练模型名称
        
    Returns:
        深度重排序器实例
    """
    return DeepReranker(model_name)
