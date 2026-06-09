"""响应工具类"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from fastapi.responses import JSONResponse
from typing import List, Dict, Any, Callable
from api.schemas.question import SourceInfo, QualityMetrics
from api.middleware import APIResponse
from domain.exceptions.base_exceptions import (
    ValidationException, BusinessLogicException, 
    ExternalServiceException, DataAccessException
)
import logging


class ResponseUtils:
    """响应工具类"""
    
    @staticmethod
    def process_sources(sources_data: List[Dict[str, Any]]) -> List[SourceInfo]:
        """处理来源信息
        
        Args:
            sources_data: 来源数据列表
            
        Returns:
            处理后的SourceInfo列表
        """
        # 数据库领域知识点分类体系（用于从关键词推断知识点）
        # 注意：顺序很重要，更具体的术语应该放在前面
        # 每个类别包含两类术语：核心术语（必须匹配）和辅助术语（可选匹配）
        knowledge_points_mapping = {
            '索引': {
                'core': ['索引', 'index', 'b树', 'b-tree', 'b+树', '哈希', 'hash', '聚簇', 'cluster'],
                'auxiliary': ['查询优化', '性能']
            },
            '事务管理': {
                'core': ['事务', 'transaction', 'acid', '原子性', 'atomicity', '一致性', 'consistency', '隔离性', 'isolation', '持久性', 'durability', '回滚', 'rollback', '提交', 'commit'],
                'auxiliary': ['并发控制']
            },
            '完整性约束': {
                'core': ['主键', 'primary key', '外键', 'foreign key', '约束', 'constraint', '完整性', 'integrity', '唯一键', 'unique', '检查约束', 'check'],
                'auxiliary': ['数据模型']
            },
            '视图': {
                'core': ['视图', 'view', '虚拟表', '物化视图'],
                'auxiliary': ['sql', '查询']
            },
            '存储过程与触发器': {
                'core': ['存储过程', 'stored procedure', '触发器', 'trigger', '游标', 'cursor'],
                'auxiliary': ['函数', 'function', 'sql']
            },
            '并发控制': {
                'core': ['并发', 'concurrency', '锁', 'lock', '死锁', 'deadlock', '隔离级别', 'locking', '并发控制'],
                'auxiliary': ['事务']
            },
            '恢复与备份': {
                'core': ['恢复', 'recovery', '备份', 'backup', '日志', 'log', '事务日志', '故障恢复'],
                'auxiliary': ['事务']
            },
            '数据库设计': {
                'core': ['范式', 'normal form', '规范化', 'normalization', '1nf', '2nf', '3nf', 'bcnf', '函数依赖', 'functional dependency', '多值依赖', '数据冗余'],
                'auxiliary': ['数据模型']
            },
            '查询优化': {
                'core': ['查询优化', 'query optimization', '执行计划', 'optimizer', '性能调优'],
                'auxiliary': ['索引', '性能']
            },
            '安全性': {
                'core': ['权限', 'privilege', '授权', 'grant', '撤销', 'revoke', '角色', 'role', '安全', 'security'],
                'auxiliary': ['用户', 'user']
            },
            '数据仓库': {
                'core': ['数据仓库', 'data warehouse', 'olap', '多维分析', '数据集市', 'data mart'],
                'auxiliary': ['数据库']
            },
            'SQL语言': {
                'core': ['select', 'insert', 'update', 'delete', 'create', 'drop', 'alter', 'join', 'inner', 'outer', 'left', 'right', 'group by', 'order by', 'where', 'having', 'distinct', 'union', 'intersect', 'except'],
                'auxiliary': ['from', 'as', 'on', 'and', 'or', 'not', 'in', 'like', 'between', 'sql', '查询', 'query']
            },
            '数据模型': {
                'core': ['关系', 'relation', '实体', 'entity', '属性', 'attribute', '联系', 'relationship', 'e-r', 'er', '模式', 'schema', '实例', 'instance'],
                'auxiliary': ['表', 'table', '数据库']
            },
            '基础概念': {
                'core': ['数据库', 'database', 'dbms', '数据管理', '数据存储', '关系数据库', '结构化查询语言'],
                'auxiliary': ['sql', 'query', '查询']
            }
        }
        
        def infer_knowledge_point(keywords: List[str]) -> str:
            """从关键词推断知识点"""
            if not keywords:
                return '未知'
            
            keywords_lower = [kw.lower() for kw in keywords]
            
            # 统计每个知识点类别的核心术语和辅助术语匹配情况
            match_scores = {}
            for knowledge_point, terms in knowledge_points_mapping.items():
                core_terms = terms.get('core', [])
                auxiliary_terms = terms.get('auxiliary', [])
                
                core_matches = 0
                auxiliary_matches = 0
                
                # 检查核心术语匹配（使用完整词匹配，避免子字符串误匹配）
                for term in core_terms:
                    term_lower = term.lower()
                    for kw in keywords_lower:
                        # 使用完整词匹配：要么完全相等，要么用空格分隔的词中包含
                        if term_lower == kw or (' ' + term_lower + ' ') in (' ' + kw + ' '):
                            core_matches += 1
                            break  # 每个核心术语只算一次
                
                # 只有核心术语匹配才考虑该类别
                if core_matches == 0:
                    continue
                
                # 检查辅助术语匹配（使用完整词匹配）
                for term in auxiliary_terms:
                    term_lower = term.lower()
                    for kw in keywords_lower:
                        if term_lower == kw or (' ' + term_lower + ' ') in (' ' + kw + ' '):
                            auxiliary_matches += 1
                            break  # 每个辅助术语只算一次
                
                # 计算得分：核心术语每个10分，辅助术语每个1分
                score = core_matches * 10 + auxiliary_matches
                match_scores[knowledge_point] = score
            
            if not match_scores:
                return '未知'
            
            # 找到得分最高的知识点类别
            max_score = max(match_scores.values())
            best_matches = [kp for kp, score in match_scores.items() if score == max_score]
            
            # 如果有多个类别得分相同，选择更具体的（排在前面的）
            for knowledge_point in knowledge_points_mapping.keys():
                if knowledge_point in best_matches:
                    return knowledge_point
            
            return '未知'
        
        sources = []
        for source in sources_data:
            # 处理source字段 - 确保是文件名而不是知识点
            source_value = source.get("source", "未知")
            
            # 如果source看起来像知识点（太长或包含特定标记），尝试从metadata中获取文件名
            metadata = source.get('metadata', {})
            if metadata and 'source' in metadata:
                # 优先使用metadata中的source字段
                source_value = metadata['source']
            elif len(source_value) > 100 or '知识点' in source_value:
                # 如果source太长或包含"知识点"标记，可能是知识点而不是文件名
                # 尝试从其他字段获取文件名
                source_value = metadata.get('filename', metadata.get('courseware', source_value))
            
            # 处理chapter字段，确保是整数
            chapter = source.get('chapter')
            try:
                chapter = int(chapter) if chapter is not None else None
            except (ValueError, TypeError):
                chapter = None
            
            # 处理relevance_score字段，确保在0.0-1.0范围内
            # 优先使用relevance_score字段，如果没有则使用score字段
            relevance_score = source.get('relevance_score', source.get('score', 0.0))
            try:
                relevance_score = float(relevance_score)
                # 限制在0.0-1.0范围内
                if relevance_score > 1.0:
                    relevance_score = relevance_score / 100.0  # 可能是百分比
                relevance_score = max(0.0, min(1.0, relevance_score))
            except (ValueError, TypeError):
                relevance_score = 0.0
            
            # 构建category字段 - 显示章节信息
            if chapter is not None and chapter > 0:
                category = f"第{chapter}章"
            else:
                category = source.get('category', '未知')
            
            # 提取或推断知识点
            # 优先从关键词推断，因为metadata中的knowledge_point可能不准确
            keywords = source.get('keywords', [])
            if not keywords:
                keywords = metadata.get('keywords', [])
            if isinstance(keywords, str):
                keywords = [keywords]
            
            # 从关键词推断知识点
            knowledge_point = infer_knowledge_point(keywords)
            
            # 如果推断结果为'未知'，才使用已有的knowledge_point值
            if knowledge_point == '未知':
                knowledge_point = source.get('knowledge_point', '')
                if not knowledge_point:
                    knowledge_point = metadata.get('knowledge_point', '未知')
            
            # 处理page字段
            page = source.get('page')
            if page is None:
                page = metadata.get('page')
            try:
                page = int(page) if page is not None else None
            except (ValueError, TypeError):
                page = None
            
            sources.append(SourceInfo(
                source=source_value,
                category=category,
                chapter=chapter,
                page=page,
                relevance_score=relevance_score,
                content=source.get('content'),
                metadata=source,
                knowledge_point=knowledge_point
            ))
        return sources
    
    @staticmethod
    def calculate_quality_metrics(answer: str, sources: List[SourceInfo]) -> QualityMetrics:
        """计算质量指标
        
        Args:
            answer: 回答内容
            sources: 来源列表
            
        Returns:
            质量指标对象
        """
        return QualityMetrics(
            answer_length=len(answer),
            avg_relevance=sum(s.relevance_score for s in sources) / len(sources) if sources else 0,
            keyword_coverage=0.8 if sources else 0
        )
    
    @staticmethod
    async def execute_async_operation(operation: Callable, *args, timeout: float = 300.0) -> Any:
        """异步执行操作（优化版）
        
        使用线程池执行同步操作，但添加了超时控制和错误处理
        
        Args:
            operation: 要执行的操作
            *args: 操作的参数
            timeout: 超时时间（秒），默认300秒
            
        Returns:
            操作的返回结果
            
        Raises:
            TimeoutError: 操作超时
            Exception: 操作执行失败
        """
        import concurrent.futures
        
        try:
            loop = asyncio.get_event_loop()
            
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = loop.run_in_executor(executor, operation, *args)
                return await asyncio.wait_for(future, timeout=timeout)
                
        except asyncio.TimeoutError:
            raise TimeoutError(f"操作执行超时（{timeout}秒）")
        except Exception as e:
            raise Exception(f"操作执行失败: {str(e)}")
    
    @staticmethod
    def handle_exception(e: Exception, error_message: str) -> JSONResponse:
        """处理异常
        
        Args:
            e: 异常对象
            error_message: 错误信息
            
        Returns:
            JSON响应
        """
        if isinstance(e, ValidationException):
            return JSONResponse(
                status_code=400,
                content=APIResponse.error(400, f"参数验证失败: {str(e)}"),
                media_type="application/json; charset=utf-8"
            )
        elif isinstance(e, BusinessLogicException):
            return JSONResponse(
                status_code=400,
                content=APIResponse.error(400, f"业务逻辑错误: {str(e)}"),
                media_type="application/json; charset=utf-8"
            )
        elif isinstance(e, ExternalServiceException):
            return JSONResponse(
                status_code=503,
                content=APIResponse.error(503, f"外部服务错误: {str(e)}"),
                media_type="application/json; charset=utf-8"
            )
        elif isinstance(e, DataAccessException):
            return JSONResponse(
                status_code=500,
                content=APIResponse.error(500, f"数据访问错误: {str(e)}"),
                media_type="application/json; charset=utf-8"
            )
        else:
            logging.error(f"{error_message}时发生未知错误: {str(e)}", exc_info=True)
            return JSONResponse(
                status_code=500,
                content=APIResponse.error(500, f"{error_message}失败: {str(e)}"),
                media_type="application/json; charset=utf-8"
            )
    
    @staticmethod
    def validate_request_params(**kwargs):
        """验证请求参数
        
        Args:
            **kwargs: 要验证的参数
            
        Returns:
            验证结果，(is_valid, error_message)
        """
        for param_name, param_value in kwargs.items():
            if param_value is None:
                return False, f"{param_name}不能为空"
            if isinstance(param_value, str) and not param_value.strip():
                return False, f"{param_name}不能为空"
        return True, None
    
    @staticmethod
    def ensure_response_data_consistency(data: Dict[str, Any]) -> Dict[str, Any]:
        """确保响应数据的一致性和空值处理
        
        Args:
            data: 原始响应数据
            
        Returns:
            处理后的响应数据
        """
        # 确保所有必需字段都有值
        processed_data = {}
        
        for key, value in data.items():
            # 处理None值
            if value is None:
                # 根据字段类型设置默认值
                if key in ['question_id', 'id']:
                    processed_data[key] = None
                elif key in ['question', 'answer', 'question_text', 'sql', 'student_sql', 'correct_sql']:
                    processed_data[key] = ""
                elif key in ['sources', 'options', 'answers']:
                    processed_data[key] = []
                elif key in ['score', 'avg_relevance', 'keyword_coverage']:
                    processed_data[key] = 0.0
                elif key in ['answer_length']:
                    processed_data[key] = 0
                elif key in ['timestamp', 'created_at', 'updated_at', 'answered_at']:
                    processed_data[key] = datetime.now().isoformat()
                elif key in ['student_id', 'session_id']:
                    processed_data[key] = "default"
                elif key in ['is_resolved']:
                    processed_data[key] = False
                else:
                    processed_data[key] = value
            else:
                # 处理非None值
                if isinstance(value, str):
                    processed_data[key] = value.strip() if value.strip() else ""
                elif isinstance(value, list):
                    processed_data[key] = value if value else []
                elif isinstance(value, dict):
                    processed_data[key] = value if value else {}
                elif isinstance(value, (int, float)):
                    processed_data[key] = value
                else:
                    processed_data[key] = value
        
        # 特殊处理：确保quality_metrics不为空
        if 'quality_metrics' in processed_data and not processed_data['quality_metrics']:
            processed_data['quality_metrics'] = {
                'answer_length': len(processed_data.get('answer', '')),
                'avg_relevance': 0.0,
                'keyword_coverage': 0.0
            }
        
        # 特殊处理：确保sources不为空且格式正确
        if 'sources' in processed_data:
            if not processed_data['sources']:
                processed_data['sources'] = []
            else:
                processed_data['sources'] = ResponseUtils.process_sources(processed_data['sources'])
                # 将SourceInfo对象转换为字典，以便正确序列化
                processed_data['sources'] = [s.dict() for s in processed_data['sources']]
        
        return processed_data
    
    @staticmethod
    def sanitize_response_data(data: Dict[str, Any]) -> Dict[str, Any]:
        """清理响应数据，移除敏感信息和无效数据
        
        Args:
            data: 原始响应数据
            
        Returns:
            清理后的响应数据
        """
        sanitized = {}
        
        # 定义需要清理的字段
        sensitive_fields = ['password', 'token', 'secret', 'key', 'api_key']
        
        for key, value in data.items():
            # 检查是否是敏感字段
            if any(sensitive in key.lower() for sensitive in sensitive_fields):
                sanitized[key] = "***REDACTED***"
            else:
                sanitized[key] = value
        
        return sanitized