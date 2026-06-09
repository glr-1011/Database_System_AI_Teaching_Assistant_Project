from typing import Dict, Any, Optional, Generator
import time
from infrastructure.llm.llm_client import LLMClient
from config.llm_config import LLMConfig
from infrastructure.retrieval.cache import cached


class OpenAIClient(LLMClient):
    """OpenAI大模型客户端"""
    
    def __init__(self):
        self.client = None
        self.model = LLMConfig.OPENAI_MODEL
        self._init_client()
    
    def _init_client(self):
        """初始化客户端"""
        try:
            import openai
            
            api_key = LLMConfig.OPENAI_API_KEY
            if not api_key:
                raise ValueError("请设置OPENAI_API_KEY环境变量")
            
            openai.api_key = api_key
            self.client = openai
            print("✓ OpenAI客户端初始化成功")
        except ImportError:
            raise ImportError("请安装OpenAI SDK: pip install openai")
        except Exception as e:
            print(f"✗ OpenAI客户端初始化失败: {e}")
            self.client = None
    
    @cached
    def chat(self, prompt: str, temperature: float = 0.3, max_tokens: int = 1024) -> str:
        """调用大模型生成回答"""
        if not self.client:
            return "大模型客户端未初始化"
        
        try:
            response = self.client.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            return response.choices[0].message.content
        except Exception as e:
            print(f"调用OpenAI模型失败: {e}")
            return f"调用大模型时出错: {str(e)}"
    
    def chat_stream(self, prompt: str, temperature: float = 0.3, max_tokens: int = 1024) -> Generator[str, None, None]:
        """流式调用大模型生成回答"""
        if not self.client:
            yield "大模型客户端未初始化"
            return
        
        try:
            response = self.client.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True
            )
            
            for chunk in response:
                if "choices" in chunk and chunk["choices"]:
                    choice = chunk["choices"][0]
                    if "delta" in choice and "content" in choice["delta"]:
                        content = choice["delta"]["content"]
                        if content:
                            yield content
                            time.sleep(0.01)
        except Exception as e:
            print(f"调用OpenAI模型失败: {e}")
            yield f"错误：{str(e)}"
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        return {
            "provider": "openai",
            "model": self.model,
            "initialized": self.client is not None
        }
