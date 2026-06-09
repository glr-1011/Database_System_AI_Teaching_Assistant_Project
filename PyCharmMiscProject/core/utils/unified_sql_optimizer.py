"""
统一SQL优化器模块

本模块整合了所有SQL优化器的功能，提供统一的接口。

整合的优化器：
1. SQLOptimizerV2 - 增强版SQL优化器（core/utils/sql_optimizer_v2.py）
   - 基础SQL语法分析和优化
   - MySQL 8.0新特性支持（窗口函数、CTE等）
   - 高级复杂度计算和性能分析
   - 知识点映射和教学集成
   - 练习题生成和学习路径推荐

2. SQLEvaluator - SQL评估器（core/utils/sql_evaluator.py）
   - SQL语法验证和预处理
   - 优化的评估算法
   - 专用缓存机制
   - 批量处理支持

使用方式：
    from core.utils.unified_sql_optimizer import UnifiedSQLOptimizer
    
    optimizer = UnifiedSQLOptimizer()
    result = optimizer.optimize("SELECT * FROM students WHERE age > 18")
"""

import os
import sys
from typing import List, Dict, Optional, Any, Tuple
from enum import Enum

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

import logging
logger = logging.getLogger(__name__)


class OptimizerMode(Enum):
    """优化器模式枚举"""
    V2 = "v2"
    EVALUATOR = "evaluator"


class UnifiedSQLOptimizer:
    """统一SQL优化器
    
    整合了多种SQL优化策略，提供统一的接口。
    主要使用SQLOptimizerV2，同时支持其他策略。
    
    Attributes:
        mode: 优化器模式
        use_cache: 是否使用缓存
    """
    
    def __init__(self, 
                 mode: OptimizerMode = OptimizerMode.V2,
                 use_cache: bool = True):
        """初始化统一SQL优化器
        
        Args:
            mode: 优化器模式（v2, evaluator）
            use_cache: 是否使用缓存
        """
        self.mode = mode
        self.use_cache = use_cache
        
        self._init_optimizers()
    
    def _init_optimizers(self):
        """初始化优化器实例"""
        self.v2_optimizer = None
        self.evaluator = None
        
        try:
            from core.utils.sql_optimizer_v2 import SQLOptimizerV2
            self.v2_optimizer = SQLOptimizerV2()
            logger.info("SQLOptimizerV2初始化成功")
        except Exception as e:
            logger.warning(f"SQLOptimizerV2初始化失败: {e}")
        
        try:
            from core.utils.sql_evaluator import SQLEvaluator
            self.evaluator = SQLEvaluator()
            logger.info("SQLEvaluator初始化成功")
        except Exception as e:
            logger.warning(f"SQLEvaluator初始化失败: {e}")
    
    def optimize(self, sql: str, **kwargs) -> Dict[str, Any]:
        """优化SQL语句
        
        Args:
            sql: SQL语句
            **kwargs: 其他参数
            
        Returns:
            优化结果字典
        """
        if self.mode == OptimizerMode.V2 and self.v2_optimizer:
            return self._v2_optimize(sql, **kwargs)
        elif self.mode == OptimizerMode.EVALUATOR and self.evaluator:
            return self._evaluator_optimize(sql, **kwargs)
        else:
            return self._fallback_optimize(sql, **kwargs)
    
    def _v2_optimize(self, sql: str, **kwargs) -> Dict[str, Any]:
        """使用V2优化器优化"""
        try:
            if hasattr(self.v2_optimizer, 'optimize'):
                result = self.v2_optimizer.optimize(sql, **kwargs)
                return result
            elif hasattr(self.v2_optimizer, 'analyze'):
                result = self.v2_optimizer.analyze(sql, **kwargs)
                return result
        except Exception as e:
            logger.error(f"V2优化器优化失败: {e}")
        
        return self._evaluator_optimize(sql, **kwargs)
    
    def _evaluator_optimize(self, sql: str, **kwargs) -> Dict[str, Any]:
        """使用评估器优化"""
        try:
            if self.evaluator and hasattr(self.evaluator, 'evaluate'):
                result = self.evaluator.evaluate(
                    question=kwargs.get('question', ''),
                    sql=sql,
                    schema=kwargs.get('schema')
                )
                return result
        except Exception as e:
            logger.error(f"评估器优化失败: {e}")
        
        return self._fallback_optimize(sql, **kwargs)
    
    def _fallback_optimize(self, sql: str, **kwargs) -> Dict[str, Any]:
        """降级优化"""
        return {
            'original_sql': sql,
            'optimized_sql': sql,
            'suggestions': ['SQL优化功能暂时不可用'],
            'issues': [],
            'complexity': {
                'level': '未知',
                'score': 0
            },
            'knowledge_points': [],
            'error': '所有优化器都不可用'
        }
    
    def evaluate(self, 
                question: str,
                sql: str,
                schema: Optional[Dict] = None,
                **kwargs) -> Dict[str, Any]:
        """评估SQL语句
        
        Args:
            question: 问题文本
            sql: SQL语句
            schema: 数据库schema
            **kwargs: 其他参数
            
        Returns:
            评估结果字典
        """
        if self.evaluator and hasattr(self.evaluator, 'evaluate'):
            try:
                result = self.evaluator.evaluate(
                    question=question,
                    sql=sql,
                    schema=schema,
                    **kwargs
                )
                return result
            except Exception as e:
                logger.error(f"评估失败: {e}")
        
        return self._fallback_evaluate(question, sql, schema, **kwargs)
    
    def _fallback_evaluate(self,
                          question: str,
                          sql: str,
                          schema: Optional[Dict],
                          **kwargs) -> Dict[str, Any]:
        """降级评估"""
        return {
            'question': question,
            'sql': sql,
            'is_correct': False,
            'score': 0,
            'feedback': 'SQL评估功能暂时不可用',
            'suggestions': [],
            'error': '评估器不可用'
        }
    
    def analyze_complexity(self, sql: str, **kwargs) -> Dict[str, Any]:
        """分析SQL复杂度
        
        Args:
            sql: SQL语句
            **kwargs: 其他参数
            
        Returns:
            复杂度分析结果
        """
        if self.v2_optimizer and hasattr(self.v2_optimizer, 'analyze_complexity'):
            try:
                result = self.v2_optimizer.analyze_complexity(sql, **kwargs)
                return result
            except Exception as e:
                logger.error(f"复杂度分析失败: {e}")
        
        return {
            'level': '未知',
            'score': 0,
            'metrics': {}
        }
    
    def get_knowledge_points(self, sql: str, **kwargs) -> List[Dict[str, Any]]:
        """获取SQL相关的知识点
        
        Args:
            sql: SQL语句
            **kwargs: 其他参数
            
        Returns:
            知识点列表
        """
        if self.v2_optimizer and hasattr(self.v2_optimizer, 'get_knowledge_points'):
            try:
                result = self.v2_optimizer.get_knowledge_points(sql, **kwargs)
                return result
            except Exception as e:
                logger.error(f"知识点获取失败: {e}")
        
        return []
    
    def validate_syntax(self, sql: str, **kwargs) -> Tuple[bool, List[str]]:
        """验证SQL语法
        
        Args:
            sql: SQL语句
            **kwargs: 其他参数
            
        Returns:
            (是否有效, 错误列表)
        """
        if self.evaluator and hasattr(self.evaluator, '_validate_sql_syntax'):
            try:
                is_valid, errors = self.evaluator._validate_sql_syntax(sql)
                return is_valid, errors
            except Exception as e:
                logger.error(f"语法验证失败: {e}")
        
        return True, []
    
    def get_available_modes(self) -> List[str]:
        """获取可用的优化器模式
        
        Returns:
            可用模式列表
        """
        modes = []
        
        if self.v2_optimizer:
            modes.append("v2")
        
        if self.evaluator:
            modes.append("evaluator")
        
        return modes
    
    def set_mode(self, mode: str):
        """设置优化器模式
        
        Args:
            mode: 模式名称（v2, evaluator）
        """
        if mode == "v2":
            self.mode = OptimizerMode.V2
        elif mode == "evaluator":
            self.mode = OptimizerMode.EVALUATOR
        else:
            logger.warning(f"未知的优化器模式: {mode}")


def get_unified_sql_optimizer(mode: str = "v2",
                             use_cache: bool = True) -> UnifiedSQLOptimizer:
    """获取统一SQL优化器实例
    
    Args:
        mode: 优化器模式（v2, evaluator）
        use_cache: 是否使用缓存
        
    Returns:
        统一SQL优化器实例
    """
    optimizer_mode = OptimizerMode.V2
    if mode == "evaluator":
        optimizer_mode = OptimizerMode.EVALUATOR
    
    return UnifiedSQLOptimizer(
        mode=optimizer_mode,
        use_cache=use_cache
    )
