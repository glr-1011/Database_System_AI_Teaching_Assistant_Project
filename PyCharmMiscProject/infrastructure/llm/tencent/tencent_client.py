"""
腾讯混元大模型客户端模块

本模块实现了腾讯混元大模型的客户端封装，提供：
1. 同步调用 - chat()方法生成回答
2. 流式调用 - chat_stream()方法实时返回结果
3. 缓存支持 - 使用装饰器缓存常见问题回答
4. 错误处理 - 完善的异常处理机制

使用示例：
    from infrastructure.llm.tencent.tencent_client import TencentClient
    
    client = TencentClient()
    answer = client.chat("什么是数据库？")
    
    # 流式调用
    for chunk in client.chat_stream("什么是数据库？"):
        print(chunk, end="")

依赖：
    - tencentcloud-sdk-python: 腾讯云SDK
    - 环境变量: TENCENT_SECRET_ID, TENCENT_SECRET_KEY
"""
from typing import Dict, Any, Optional, Generator
import time
import logging
from infrastructure.llm.llm_client import LLMClient
from config.llm_config import LLMConfig
from infrastructure.retrieval.cache import cached

logger = logging.getLogger(__name__)


class TencentClient(LLMClient):
    """腾讯混元大模型客户端
    
    实现LLMClient接口，提供腾讯混元大模型的调用能力。
    
    Attributes:
        client: 腾讯云HunyuanClient实例
        model: 使用的模型名称（默认hunyuan-pro）
    
    Methods:
        chat: 同步调用生成回答
        chat_stream: 流式调用实时返回结果
    """
    
    def __init__(self):
        self.client = None
        self.model = LLMConfig.TENCENT_HUNYUAN_MODEL
        self._init_client()
    
    def _init_client(self):
        """初始化客户端"""
        try:
            from tencentcloud.common import credential
            from tencentcloud.hunyuan.v20230901 import hunyuan_client
            
            secret_id = LLMConfig.TENCENT_SECRET_ID
            secret_key = LLMConfig.TENCENT_SECRET_KEY
            
            if not secret_id or not secret_key:
                raise ValueError("请设置TENCENT_SECRET_ID和TENCENT_SECRET_KEY环境变量")
            
            cred = credential.Credential(secret_id, secret_key)
            region = LLMConfig.TENCENT_REGION
            self.client = hunyuan_client.HunyuanClient(cred, region)
            print("[OK] 腾讯混元客户端初始化成功")
        except ImportError:
            raise ImportError("请安装腾讯云SDK: pip install tencentcloud-sdk-python")
        except Exception as e:
            print(f"[ERROR] 腾讯混元客户端初始化失败: {e}")
            self.client = None
    
    @cached
    def chat(self, prompt: str, temperature: float = 0.3, max_tokens: int = 1024) -> str:
        """调用大模型生成回答（带重试机制）"""
        if not self.client:
            logger.error("大模型客户端未初始化")
            return "大模型客户端未初始化"
        
        max_retries = 5
        retry_delay = 3  # 重试间隔（秒）
        
        for attempt in range(max_retries):
            try:
                from tencentcloud.hunyuan.v20230901 import models
                
                req = models.ChatCompletionsRequest()
                req.Model = self.model
                msg = models.Message()
                msg._Role = "user"
                msg._Content = prompt
                req.Messages = [msg]
                req.Temperature = temperature
                
                resp = self.client.ChatCompletions(req)
                
                if hasattr(resp, 'Response') and resp.Response and resp.Response.Choices:
                    content = resp.Response.Choices[0].Message.Content
                    logger.debug(f"腾讯混元调用成功，响应长度: {len(content) if content else 0}")
                    return content
                elif hasattr(resp, 'Choices') and resp.Choices:
                    content = resp.Choices[0].Message.Content
                    logger.debug(f"腾讯混元调用成功，响应长度: {len(content) if content else 0}")
                    return content
                return "抱歉，无法生成回答。"
            except Exception as e:
                error_msg = f"调用腾讯混元模型失败(尝试 {attempt+1}/{max_retries}): {type(e).__name__}: {str(e)}"
                logger.error(error_msg)
                print(error_msg)
                if "ClientNetworkError" in str(type(e).__name__) or "ConnectionResetError" in str(e):
                    logger.warning(f"网络连接错误，{retry_delay}秒后重试...")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    continue
                return f"调用大模型时出错: {str(e)}"
    
    def chat_stream(self, prompt: str, temperature: float = 0.3, max_tokens: int = 1024) -> Generator[str, None, None]:
        """流式调用大模型生成回答"""
        if not self.client:
            yield "大模型客户端未初始化"
            return
        
        try:
            from tencentcloud.hunyuan.v20230901 import models
            import json
            
            req = models.ChatCompletionsRequest()
            req.Model = self.model
            msg = models.Message()
            msg._Role = "user"
            msg._Content = prompt
            req.Messages = [msg]
            req.Temperature = temperature
            req.Stream = True
            
            resp = self.client.ChatCompletions(req)
            
            full_content = ""
            for chunk in resp:
                try:
                    if isinstance(chunk, dict) and 'data' in chunk:
                        data_str = chunk['data']
                        data = json.loads(data_str)
                        
                        if 'Choices' in data and data['Choices']:
                            choice = data['Choices'][0]
                            if 'Delta' in choice and 'Content' in choice['Delta']:
                                content = choice['Delta']['Content']
                                if content:
                                    full_content += content
                                    yield content
                except Exception as inner_e:
                    continue
            
            if not full_content:
                print("警告: 流式调用未返回任何内容")
                yield "抱歉，无法生成回答，请稍后重试。"
                
        except Exception as e:
            print(f"调用腾讯混元模型失败: {e}")
            import traceback
            traceback.print_exc()
            yield f"错误：{str(e)}"
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        return {
            "provider": "tencent",
            "model": self.model,
            "region": LLMConfig.TENCENT_REGION,
            "initialized": self.client is not None
        }
