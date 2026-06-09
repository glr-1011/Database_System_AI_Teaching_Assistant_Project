"""
实体链接增强模块

提供基于语义相似度的实体链接功能，支持：
1. 模糊匹配
2. 实体歧义处理
3. 多跳查询路径优化
4. 强化学习路径选择
"""

from .semantic_entity_linker import SemanticEntityLinker, EntityLinkingConfig
from .fuzzy_matcher import FuzzyEntityMatcher
from .disambiguation import EntityDisambiguator
from .rl_path_optimizer import RLPathOptimizer, PathOptimizationConfig

__all__ = [
    'SemanticEntityLinker',
    'EntityLinkingConfig',
    'FuzzyEntityMatcher',
    'EntityDisambiguator',
    'RLPathOptimizer',
    'PathOptimizationConfig',
]