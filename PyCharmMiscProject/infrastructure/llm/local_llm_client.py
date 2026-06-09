"""
本地LLM客户端实现
支持使用Hugging Face Transformers加载轻量级开源模型（如Qwen-7B-Chat、Llama-2-7B等）
"""

from typing import Dict, Any, Optional, Generator
import os
import sys

try:
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        pipeline,
        BitsAndBytesConfig
    )
    import torch
except ImportError:
    # 如果没有安装transformers，提供降级方案
    print("[WARNING] transformers库未安装，本地LLM功能将不可用")
    transformers_installed = False
else:
    transformers_installed = True

from .llm_client import LLMClient


class LocalLLMClient(LLMClient):
    """本地LLM客户端实现"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化本地LLM客户端
        
        Args:
            config: 配置字典，包含以下字段：
                - model_name: 模型名称（如 "Qwen/Qwen-7B-Chat"）
                - model_path: 模型本地存储路径
                - device: 运行设备（cpu, cuda, auto）
                - quantization: 量化方式（4-bit, 8-bit, None）
        """
        self.config = config
        self.model_name = config.get("model_name", "Qwen/Qwen-7B-Chat")
        self.model_path = config.get("model_path", "./model_cache")
        self.device = config.get("device", "cpu")
        self.quantization = config.get("quantization", "4-bit")
        
        self.tokenizer = None
        self.model = None
        self.pipeline = None
        
        # 检查transformers是否安装
        if not transformers_installed:
            raise ImportError("请先安装transformers库: pip install transformers torch accelerate")
        
        # 初始化模型
        self._initialize_model()
    
    def _initialize_model(self):
        """初始化模型和tokenizer"""
        print(f"[INFO] 正在加载本地LLM模型: {self.model_name}")
        
        # 构建模型路径
        local_model_path = os.path.join(self.model_path, self.model_name.replace("/", "_"))
        
        # 检查本地是否有模型
        if os.path.exists(local_model_path):
            model_name_or_path = local_model_path
            print(f"[INFO] 使用本地模型: {local_model_path}")
        else:
            model_name_or_path = self.model_name
            print(f"[INFO] 从Hugging Face下载模型: {self.model_name}")
        
        # 创建量化配置
        quantization_config = self._create_quantization_config()
        
        try:
            # 加载tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name_or_path,
                cache_dir=self.model_path,
                trust_remote_code=True
            )
            
            # 加载模型
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name_or_path,
                cache_dir=self.model_path,
                quantization_config=quantization_config,
                device_map="auto" if self.device == "auto" else None,
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )
            
            # 移动到指定设备
            if self.device != "auto" and self.device != "cuda":
                self.model = self.model.to(self.device)
            
            # 创建pipeline
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == "cuda" else -1
            )
            
            print(f"[SUCCESS] 本地LLM模型加载成功: {self.model_name}")
            
        except Exception as e:
            print(f"[ERROR] 加载本地LLM模型失败: {e}")
            # 降级到简单的规则引擎
            self._fallback_to_rule_engine()
    
    def _create_quantization_config(self):
        """创建量化配置"""
        if self.quantization == "4-bit":
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16
            )
        elif self.quantization == "8-bit":
            return BitsAndBytesConfig(load_in_8bit=True)
        else:
            return None
    
    def _fallback_to_rule_engine(self):
        """降级到规则引擎（当无法加载LLM时使用）"""
        print("[WARNING] 降级到规则引擎模式")
        self.use_rule_engine = True
        # 定义一些简单的规则回复
        self.rule_responses = {
            "acid": "ACID是事务的四个基本属性：原子性(Atomicity)、一致性(Consistency)、隔离性(Isolation)、持久性(Durability)。",
            "事务": "事务是数据库操作的基本单位，具有ACID特性。",
            "sql": "SQL是结构化查询语言，用于管理关系数据库。",
            "索引": "索引是数据库中用于加速查询的数据结构。",
            "主键": "主键是唯一标识表中记录的字段或字段组合。",
            "外键": "外键用于建立表之间的关联关系。",
        }
    
    def chat(self, prompt: str, temperature: float = 0.3, max_tokens: int = 1024) -> str:
        """调用本地LLM生成回答"""
        if self.use_rule_engine:
            return self._rule_engine_response(prompt)
        
        try:
            # 构建对话格式
            messages = [
                {"role": "system", "content": "你是一个数据库课程的AI助教，请用简洁明了的语言回答问题。"},
                {"role": "user", "content": prompt}
            ]
            
            # 生成回答
            response = self.pipeline(
                messages,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            return response[0]["generated_text"][-1]["content"]
            
        except Exception as e:
            print(f"[ERROR] 调用本地LLM失败: {e}")
            return self._rule_engine_response(prompt)
    
    def chat_stream(self, prompt: str, temperature: float = 0.3, max_tokens: int = 1024) -> Generator[str, None, None]:
        """流式调用本地LLM生成回答"""
        if self.use_rule_engine:
            response = self._rule_engine_response(prompt)
            for char in response:
                yield char
            return
        
        try:
            # 构建对话格式
            messages = [
                {"role": "system", "content": "你是一个数据库课程的AI助教，请用简洁明了的语言回答问题。"},
                {"role": "user", "content": prompt}
            ]
            
            # 流式生成回答
            for chunk in self.pipeline(
                messages,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                stream=True
            ):
                text = chunk[0]["generated_text"][-1]["content"]
                if text:
                    yield text
                    
        except Exception as e:
            print(f"[ERROR] 流式调用本地LLM失败: {e}")
            response = self._rule_engine_response(prompt)
            for char in response:
                yield char
    
    def _rule_engine_response(self, prompt: str) -> str:
        """规则引擎回复（降级方案）"""
        prompt_lower = prompt.lower()
        
        # 检查是否匹配预定义规则
        for keyword, response in self.rule_responses.items():
            if keyword in prompt_lower:
                return response
        
        # 默认回复
        return "我正在学习数据库知识，请尝试提问关于ACID、事务、SQL、索引等相关问题。"
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        if self.use_rule_engine:
            return {
                "model_name": "Rule Engine (Fallback)",
                "device": "CPU",
                "quantization": "None",
                "status": "fallback"
            }
        
        return {
            "model_name": self.model_name,
            "device": self.device,
            "quantization": self.quantization,
            "status": "loaded"
        }


# 测试本地LLM客户端
if __name__ == "__main__":
    config = {
        "model_name": "Qwen/Qwen-7B-Chat",
        "model_path": "./model_cache",
        "device": "cpu",
        "quantization": "4-bit"
    }
    
    try:
        client = LocalLLMClient(config)
        print(f"模型信息: {client.get_model_info()}")
        
        # 测试问答
        questions = [
            "什么是ACID?",
            "事务的隔离级别有哪些?",
            "什么是索引?"
        ]
        
        for question in questions:
            print(f"\n问题: {question}")
            answer = client.chat(question)
            print(f"回答: {answer}")
            
    except Exception as e:
        print(f"测试失败: {e}")