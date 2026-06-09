from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Generator


class LLMClient(ABC):
    """大语言模型客户端抽象基类"""
    
    @abstractmethod
    def chat(self, prompt: str, temperature: float = 0.3, max_tokens: int = 1024) -> str:
        """调用大模型生成回答"""
        pass
    
    @abstractmethod
    def chat_stream(self, prompt: str, temperature: float = 0.3, max_tokens: int = 1024) -> Generator[str, None, None]:
        """流式调用大模型生成回答"""
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        pass
