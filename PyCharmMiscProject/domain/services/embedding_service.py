from typing import List, Optional
from config.config import settings


class EmbeddingService:
    """嵌入服务"""
    
    def __init__(self):
        self.model = settings.EMBEDDING_MODEL
        self.embedding_model = None
        self._init_embedding_model()
    
    def _init_embedding_model(self):
        """初始化嵌入模型"""
        try:
            from core.utils.embedding_model_manager import get_embedding_model
            self.embedding_model = get_embedding_model(self.model)
            print(f"✓ 嵌入模型 {self.model} 初始化成功")
        except ImportError:
            print("请安装 sentence-transformers: pip install sentence-transformers")
            self.embedding_model = None
        except Exception as e:
            print(f"✗ 嵌入模型初始化失败: {e}")
            self.embedding_model = None
    
    def embed_text(self, text: str) -> List[float]:
        """生成文本嵌入
        
        Args:
            text: 要嵌入的文本
        
        Returns:
            嵌入向量
        """
        if not self.embedding_model:
            return []
        
        try:
            embedding = self.embedding_model.encode(text)
            return embedding.tolist()
        except Exception as e:
            print(f"生成嵌入失败: {e}")
            return []
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """批量生成文本嵌入
        
        Args:
            texts: 要嵌入的文本列表
        
        Returns:
            嵌入向量列表
        """
        if not self.embedding_model:
            return [[] for _ in texts]
        
        try:
            embeddings = self.embedding_model.encode(texts)
            return embeddings.tolist()
        except Exception as e:
            print(f"批量生成嵌入失败: {e}")
            return [[] for _ in texts]
    
    def get_service_info(self) -> dict:
        """获取服务信息"""
        return {
            "model": self.model,
            "initialized": self.embedding_model is not None
        }
