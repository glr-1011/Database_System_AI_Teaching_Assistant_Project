from transformers import BartForConditionalGeneration, BartTokenizer
import torch
from typing import Optional


class ContentSummarizer:
    """内容概括生成器
    
    使用BART模型生成文档内容的简要概括
    """
    
    def __init__(self, model_name: str = "facebook/bart-large-cnn"):
        """初始化内容概括生成器
        
        Args:
            model_name: 预训练模型名称
        """
        self.tokenizer = BartTokenizer.from_pretrained(model_name)
        self.model = BartForConditionalGeneration.from_pretrained(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
    
    def summarize(self, text: str, max_length: int = 150, min_length: int = 30) -> str:
        """生成内容概括
        
        Args:
            text: 原始文本
            max_length: 概括的最大长度
            min_length: 概括的最小长度
            
        Returns:
            生成的内容概括
        """
        # 处理长文本
        if len(text) > 1000:
            text = text[:1000]
        
        inputs = self.tokenizer(
            text,
            max_length=1024,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)
        
        summary_ids = self.model.generate(
            inputs["input_ids"],
            max_length=max_length,
            min_length=min_length,
            num_beams=4,
            early_stopping=True
        )
        
        summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        return summary
    
    def batch_summarize(self, texts: list, max_length: int = 150, min_length: int = 30) -> list:
        """批量生成内容概括
        
        Args:
            texts: 原始文本列表
            max_length: 概括的最大长度
            min_length: 概括的最小长度
            
        Returns:
            生成的内容概括列表
        """
        summaries = []
        for text in texts:
            summary = self.summarize(text, max_length, min_length)
            summaries.append(summary)
        return summaries


def get_content_summarizer(model_name: str = "facebook/bart-large-cnn") -> ContentSummarizer:
    """获取内容概括生成器实例
    
    Args:
        model_name: 预训练模型名称
        
    Returns:
        内容概括生成器实例
    """
    return ContentSummarizer(model_name)
