"""
流式输出模块

提供统一的流式输出接口，支持在线和离线问答场景。
该模块封装了流式响应的生成和管理逻辑，确保前端能够实时接收回答。

主要功能：
1. 流式响应生成器 - 逐步生成回答内容
2. 流式响应包装器 - 包装流式数据为SSE格式
3. 流式响应缓存 - 缓存流式数据用于历史查询
4. 流式响应管理器 - 管理多个并发流式会话
"""

from typing import Generator, Dict, Any, Optional, List
import json
import time
import asyncio
from datetime import datetime
from enum import Enum


class StreamEventType(Enum):
    """流式事件类型"""
    START = "start"           # 开始生成
    CONTENT = "content"        # 内容片段
    SOURCES = "sources"        # 检索来源
    METRICS = "metrics"        # 质量指标
    ERROR = "error"            # 错误
    END = "end"                # 结束生成


class StreamEvent:
    """流式事件
    
    表示流式输出中的一个事件，包含事件类型、数据和元信息
    """
    
    def __init__(self, 
                 event_type: StreamEventType,
                 data: Any,
                 metadata: Optional[Dict[str, Any]] = None):
        """
        初始化流式事件
        
        Args:
            event_type: 事件类型
            data: 事件数据
            metadata: 元信息（可选）
        """
        self.event_type = event_type
        self.data = data
        self.metadata = metadata or {}
        self.timestamp = datetime.now().isoformat()
    
    def to_sse_format(self) -> str:
        """
        转换为SSE（Server-Sent Events）格式
        
        Returns:
            SSE格式的字符串
        """
        event_data = {
            "type": self.event_type.value,
            "data": self.data,
            "timestamp": self.timestamp,
            **self.metadata
        }
        
        # SSE格式: data: {json}\n\n
        return f"data: {json.dumps(event_data, ensure_ascii=False)}\n\n"
    
    def to_dict(self) -> Dict[str, Any]:
        """
        转换为字典格式
        
        Returns:
            字典格式的数据
        """
        return {
            "type": self.event_type.value,
            "data": self.data,
            "timestamp": self.timestamp,
            **self.metadata
        }


class StreamingResponseGenerator:
    """流式响应生成器
    
    负责逐步生成回答内容，支持多种事件类型
    """
    
    def __init__(self, 
                 question: str,
                 student_id: str,
                 session_id: str,
                 question_id: Optional[int] = None):
        """
        初始化流式响应生成器
        
        Args:
            question: 学生问题
            student_id: 学生ID
            session_id: 会话ID
            question_id: 问题ID（可选）
        """
        self.question = question
        self.student_id = student_id
        self.session_id = session_id
        self.question_id = question_id
        self.start_time = time.time()
        self.content_buffer = []
        self.sources = []
        self.metrics = {}
        self.is_completed = False
        self.error = None
    
    def generate_start_event(self) -> StreamEvent:
        """
        生成开始事件
        
        Returns:
            开始事件
        """
        return StreamEvent(
            event_type=StreamEventType.START,
            data={
                "question": self.question,
                "student_id": self.student_id,
                "session_id": self.session_id,
                "question_id": self.question_id
            }
        )
    
    def generate_content_event(self, content: str, is_final: bool = False) -> StreamEvent:
        """
        生成内容事件
        
        Args:
            content: 内容片段
            is_final: 是否为最后一段内容
            
        Returns:
            内容事件
        """
        self.content_buffer.append(content)
        
        if is_final:
            self.is_completed = True
        
        return StreamEvent(
            event_type=StreamEventType.CONTENT,
            data={
                "content": content,
                "is_final": is_final,
                "accumulated_length": len(''.join(self.content_buffer))
            }
        )
    
    def generate_sources_event(self, sources: List[Dict[str, Any]]) -> StreamEvent:
        """
        生成来源事件
        
        Args:
            sources: 检索来源列表
            
        Returns:
            来源事件
        """
        self.sources = sources
        
        return StreamEvent(
            event_type=StreamEventType.SOURCES,
            data={
                "sources": sources,
                "count": len(sources)
            }
        )
    
    def generate_metrics_event(self, metrics: Dict[str, Any]) -> StreamEvent:
        """
        生成质量指标事件
        
        Args:
            metrics: 质量指标
            
        Returns:
            质量指标事件
        """
        self.metrics = metrics
        
        return StreamEvent(
            event_type=StreamEventType.METRICS,
            data=metrics
        )
    
    def generate_error_event(self, error: str) -> StreamEvent:
        """
        生成错误事件
        
        Args:
            error: 错误信息
            
        Returns:
            错误事件
        """
        self.error = error
        self.is_completed = True
        
        return StreamEvent(
            event_type=StreamEventType.ERROR,
            data={
                "error": error,
                "question": self.question
            }
        )
    
    def generate_end_event(self) -> StreamEvent:
        """
        生成结束事件
        
        Returns:
            结束事件
        """
        self.is_completed = True
        total_time = time.time() - self.start_time
        
        return StreamEvent(
            event_type=StreamEventType.END,
            data={
                "question": self.question,
                "total_time": total_time,
                "content_length": len(''.join(self.content_buffer)),
                "sources_count": len(self.sources),
                "question_id": self.question_id
            }
        )
    
    def get_full_content(self) -> str:
        """
        获取完整内容
        
        Returns:
            完整的回答内容
        """
        return ''.join(self.content_buffer)
    
    def get_summary(self) -> Dict[str, Any]:
        """
        获取摘要信息
        
        Returns:
            摘要信息字典
        """
        return {
            "question": self.question,
            "student_id": self.student_id,
            "session_id": self.session_id,
            "question_id": self.question_id,
            "content": self.get_full_content(),
            "sources": self.sources,
            "metrics": self.metrics,
            "total_time": time.time() - self.start_time,
            "is_completed": self.is_completed,
            "error": self.error
        }


class StreamingResponseWrapper:
    """流式响应包装器
    
    将流式事件包装为SSE格式，用于HTTP响应
    """
    
    @staticmethod
    def wrap_events(events: List[StreamEvent]) -> Generator[str, None, None]:
        """
        包装多个事件为SSE格式
        
        Args:
            events: 事件列表
            
        Yields:
            SSE格式的事件字符串
        """
        for event in events:
            yield event.to_sse_format()
    
    @staticmethod
    def wrap_generator(event_generator: Generator[StreamEvent, None, None]) -> Generator[str, None, None]:
        """
        包装事件生成器为SSE格式
        
        Args:
            event_generator: 事件生成器
            
        Yields:
            SSE格式的事件字符串
        """
        try:
            for event in event_generator:
                yield event.to_sse_format()
        except GeneratorExit:
            pass
        except Exception as e:
            error_event = StreamEvent(
                event_type=StreamEventType.ERROR,
                data={"error": str(e)}
            )
            yield error_event.to_sse_format()


class StreamingCache:
    """流式响应缓存
    
    缓存流式响应的完整内容，用于历史查询
    """
    
    def __init__(self, max_size: int = 1000):
        """
        初始化缓存
        
        Args:
            max_size: 最大缓存数量
        """
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.max_size = max_size
        self.access_order: List[str] = []
    
    def add(self, key: str, summary: Dict[str, Any]):
        """
        添加缓存
        
        Args:
            key: 缓存键（通常是question_id或session_id）
            summary: 摘要信息
        """
        # 如果缓存已满，删除最旧的
        if len(self.cache) >= self.max_size:
            oldest_key = self.access_order.pop(0)
            del self.cache[oldest_key]
        
        self.cache[key] = summary
        self.access_order.append(key)
    
    def get(self, key: str) -> Optional[Dict[str, Any]]:
        """
        获取缓存
        
        Args:
            key: 缓存键
            
        Returns:
            摘要信息，如果不存在则返回None
        """
        if key in self.cache:
            # 更新访问顺序
            self.access_order.remove(key)
            self.access_order.append(key)
            return self.cache[key]
        return None
    
    def remove(self, key: str):
        """
        删除缓存
        
        Args:
            key: 缓存键
        """
        if key in self.cache:
            del self.cache[key]
            self.access_order.remove(key)
    
    def clear(self):
        """清空缓存"""
        self.cache.clear()
        self.access_order.clear()
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取缓存统计信息
        
        Returns:
            统计信息字典
        """
        return {
            "size": len(self.cache),
            "max_size": self.max_size,
            "usage_percent": len(self.cache) / self.max_size * 100 if self.max_size > 0 else 0
        }


class StreamingManager:
    """流式响应管理器
    
    管理多个并发流式会话
    """
    
    def __init__(self):
        """初始化管理器"""
        self.active_sessions: Dict[str, StreamingResponseGenerator] = {}
        self.cache = StreamingCache()
    
    def create_session(self, 
                     question: str,
                     student_id: str,
                     session_id: str,
                     question_id: Optional[int] = None) -> StreamingResponseGenerator:
        """
        创建新的流式会话
        
        Args:
            question: 学生问题
            student_id: 学生ID
            session_id: 会话ID
            question_id: 问题ID（可选）
            
        Returns:
            流式响应生成器
        """
        session_key = f"{session_id}_{question_id}" if question_id else session_id
        
        generator = StreamingResponseGenerator(
            question=question,
            student_id=student_id,
            session_id=session_id,
            question_id=question_id
        )
        
        self.active_sessions[session_key] = generator
        return generator
    
    def get_session(self, session_key: str) -> Optional[StreamingResponseGenerator]:
        """
        获取流式会话
        
        Args:
            session_key: 会话键
            
        Returns:
            流式响应生成器，如果不存在则返回None
        """
        return self.active_sessions.get(session_key)
    
    def complete_session(self, session_key: str):
        """
        完成流式会话
        
        Args:
            session_key: 会话键
        """
        if session_key in self.active_sessions:
            generator = self.active_sessions[session_key]
            
            # 缓存会话摘要
            if generator.question_id:
                self.cache.add(str(generator.question_id), generator.get_summary())
            
            # 删除活跃会话
            del self.active_sessions[session_key]
    
    def get_cached_response(self, question_id: int) -> Optional[Dict[str, Any]]:
        """
        获取缓存的响应
        
        Args:
            question_id: 问题ID
            
        Returns:
            缓存的摘要信息，如果不存在则返回None
        """
        return self.cache.get(str(question_id))
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取统计信息
        
        Returns:
            统计信息字典
        """
        return {
            "active_sessions": len(self.active_sessions),
            "cache_stats": self.cache.get_stats()
        }


# 全局流式管理器实例
streaming_manager = StreamingManager()
