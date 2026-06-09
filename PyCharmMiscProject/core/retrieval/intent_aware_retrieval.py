"""
意图感知检索增强模块

利用查询意图识别结果优化检索策略，提高检索相关性。

功能：
1. 根据意图调整检索权重
2. 根据领域过滤和排序结果
3. 根据复杂度调整检索参数
4. 多意图融合检索
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class RetrievalConfig:
    """检索配置"""
    top_k: int = 10
    min_score: float = 0.3
    vector_weight: float = 0.6
    keyword_weight: float = 0.3
    knowledge_graph_weight: float = 0.1
    use_reranking: bool = True
    use_query_expansion: bool = True
    diversity_factor: float = 0.5


class IntentAwareRetrievalEnhancer:
    """意图感知的检索增强器
    
    根据查询意图动态调整检索策略，提高检索相关性。
    """
    
    INTENT_WEIGHT_PROFILES = {
        'concept': {
            'definition_weight': 1.5,
            'explanation_weight': 1.3,
            'example_weight': 0.8,
            'code_weight': 0.5,
            'preferred_content_types': ['definition', 'explanation', 'concept'],
            'min_score': 0.35,
            'diversity_factor': 0.3
        },
        'comparison': {
            'comparison_weight': 1.6,
            'difference_weight': 1.5,
            'feature_weight': 1.2,
            'preferred_content_types': ['comparison', 'difference', 'feature'],
            'min_score': 0.3,
            'diversity_factor': 0.4
        },
        'application': {
            'example_weight': 1.5,
            'tutorial_weight': 1.4,
            'code_weight': 1.3,
            'step_weight': 1.2,
            'preferred_content_types': ['example', 'tutorial', 'code', 'step'],
            'min_score': 0.3,
            'diversity_factor': 0.5
        },
        'example': {
            'code_weight': 1.6,
            'example_weight': 1.5,
            'sample_weight': 1.4,
            'template_weight': 1.2,
            'preferred_content_types': ['code', 'example', 'sample', 'template'],
            'min_score': 0.25,
            'diversity_factor': 0.6
        },
        'explanation': {
            'reason_weight': 1.5,
            'principle_weight': 1.4,
            'theory_weight': 1.3,
            'mechanism_weight': 1.2,
            'preferred_content_types': ['reason', 'principle', 'theory', 'mechanism'],
            'min_score': 0.35,
            'diversity_factor': 0.3
        },
        'troubleshooting': {
            'solution_weight': 1.6,
            'error_weight': 1.5,
            'fix_weight': 1.4,
            'debug_weight': 1.3,
            'preferred_content_types': ['solution', 'error', 'fix', 'debug'],
            'min_score': 0.25,
            'diversity_factor': 0.5
        },
        'optimization': {
            'performance_weight': 1.5,
            'optimize_weight': 1.4,
            'improve_weight': 1.3,
            'tuning_weight': 1.2,
            'preferred_content_types': ['performance', 'optimization', 'improve', 'tuning'],
            'min_score': 0.3,
            'diversity_factor': 0.4
        },
        'syntax': {
            'syntax_weight': 1.6,
            'command_weight': 1.5,
            'statement_weight': 1.4,
            'format_weight': 1.3,
            'preferred_content_types': ['syntax', 'command', 'statement', 'format'],
            'min_score': 0.3,
            'diversity_factor': 0.6
        },
        'best_practice': {
            'guideline_weight': 1.5,
            'recommend_weight': 1.4,
            'best_weight': 1.3,
            'standard_weight': 1.2,
            'preferred_content_types': ['guideline', 'recommendation', 'best_practice', 'standard'],
            'min_score': 0.35,
            'diversity_factor': 0.4
        },
        'theory': {
            'theory_weight': 1.5,
            'algorithm_weight': 1.4,
            'proof_weight': 1.3,
            'academic_weight': 1.2,
            'preferred_content_types': ['theory', 'algorithm', 'proof', 'academic'],
            'min_score': 0.4,
            'diversity_factor': 0.3
        }
    }
    
    DOMAIN_KEYWORD_BOOST = {
        'sql_basic': {
            'keywords': ['SELECT', 'FROM', 'WHERE', '查询', '基本', '基础'],
            'boost': 1.3
        },
        'sql_ddl': {
            'keywords': ['CREATE', 'ALTER', 'DROP', '表结构', '定义', 'DDL'],
            'boost': 1.3
        },
        'sql_dml': {
            'keywords': ['INSERT', 'UPDATE', 'DELETE', '数据操作', 'DML'],
            'boost': 1.2
        },
        'sql_query': {
            'keywords': ['JOIN', '子查询', 'GROUP BY', '连接', '聚合', '嵌套'],
            'boost': 1.4
        },
        'transaction': {
            'keywords': ['事务', 'ACID', '并发', '锁', '隔离', 'transaction'],
            'boost': 1.4
        },
        'normalization': {
            'keywords': ['范式', '规范化', '函数依赖', 'NF', 'normalization'],
            'boost': 1.3
        },
        'index': {
            'keywords': ['索引', 'B树', '哈希', 'index', '性能'],
            'boost': 1.4
        },
        'security': {
            'keywords': ['安全', '权限', '加密', '认证', '授权'],
            'boost': 1.2
        },
        'backup_recovery': {
            'keywords': ['备份', '恢复', '日志', 'checkpoint', 'restore'],
            'boost': 1.2
        },
        'performance': {
            'keywords': ['性能', '优化', '执行计划', '调优', 'performance'],
            'boost': 1.5
        },
        'database_design': {
            'keywords': ['ER图', '实体', '关系', '设计', 'ER model'],
            'boost': 1.3
        },
        'advanced_sql': {
            'keywords': ['存储过程', '触发器', '游标', '函数', 'procedure', 'trigger'],
            'boost': 1.3
        }
    }
    
    COMPLEXITY_PARAMS = {
        'simple': {
            'top_k': 5,
            'min_score': 0.4,
            'use_reranking': False,
            'use_query_expansion': False,
            'diversity_factor': 0.2
        },
        'medium': {
            'top_k': 10,
            'min_score': 0.3,
            'use_reranking': True,
            'use_query_expansion': True,
            'diversity_factor': 0.5
        },
        'complex': {
            'top_k': 15,
            'min_score': 0.25,
            'use_reranking': True,
            'use_query_expansion': True,
            'diversity_factor': 0.7
        }
    }
    
    def __init__(self):
        """初始化意图感知检索增强器"""
        pass
    
    def get_retrieval_config(self, 
                             primary_intent: str,
                             secondary_intents: List[str],
                             domains: List[str],
                             complexity: str) -> RetrievalConfig:
        """根据意图获取检索配置
        
        Args:
            primary_intent: 主要意图
            secondary_intents: 次要意图列表
            domains: 领域列表
            complexity: 复杂度
            
        Returns:
            检索配置
        """
        base_config = self.COMPLEXITY_PARAMS.get(complexity, self.COMPLEXITY_PARAMS['medium'])
        
        intent_profile = self.INTENT_WEIGHT_PROFILES.get(
            primary_intent, 
            self.INTENT_WEIGHT_PROFILES['concept']
        )
        
        config = RetrievalConfig(
            top_k=base_config['top_k'],
            min_score=max(base_config['min_score'], intent_profile.get('min_score', 0.3)),
            use_reranking=base_config['use_reranking'],
            use_query_expansion=base_config['use_query_expansion'],
            diversity_factor=base_config['diversity_factor']
        )
        
        return config
    
    def compute_intent_weight(self, 
                             result: Dict[str, Any],
                             primary_intent: str,
                             domains: List[str]) -> float:
        """计算意图相关的权重调整因子
        
        Args:
            result: 检索结果
            primary_intent: 主要意图
            domains: 领域列表
            
        Returns:
            权重调整因子
        """
        weight = 1.0
        
        intent_profile = self.INTENT_WEIGHT_PROFILES.get(primary_intent, {})
        
        content = result.get('content', '').lower()
        metadata = result.get('metadata', {})
        content_type = metadata.get('content_type', '')
        
        if content_type in intent_profile.get('preferred_content_types', []):
            weight *= 1.3
        
        for weight_key, weight_value in intent_profile.items():
            if weight_key.endswith('_weight') and weight_key != 'preferred_content_types':
                keyword = weight_key.replace('_weight', '')
                if keyword in content:
                    weight *= weight_value ** 0.5
        
        for domain in domains:
            if domain in self.DOMAIN_KEYWORD_BOOST:
                domain_config = self.DOMAIN_KEYWORD_BOOST[domain]
                for keyword in domain_config['keywords']:
                    if keyword.lower() in content:
                        weight *= domain_config['boost'] ** 0.3
                        break
        
        return weight
    
    def rerank_by_intent(self,
                        results: List[Dict[str, Any]],
                        primary_intent: str,
                        secondary_intents: List[str],
                        domains: List[str],
                        complexity: str) -> List[Dict[str, Any]]:
        """根据意图重新排序结果
        
        Args:
            results: 原始检索结果
            primary_intent: 主要意图
            secondary_intents: 次要意图列表
            domains: 领域列表
            complexity: 复杂度
            
        Returns:
            重排序后的结果
        """
        if not results:
            return results
        
        scored_results = []
        for result in results:
            base_score = result.get('score', 0.5)
            
            intent_weight = self.compute_intent_weight(
                result, primary_intent, domains
            )
            
            adjusted_score = base_score * intent_weight
            
            result_copy = result.copy()
            result_copy['intent_adjusted_score'] = adjusted_score
            result_copy['intent_weight'] = intent_weight
            scored_results.append(result_copy)
        
        scored_results.sort(key=lambda x: x['intent_adjusted_score'], reverse=True)
        
        return scored_results
    
    def filter_by_intent(self,
                        results: List[Dict[str, Any]],
                        primary_intent: str,
                        domains: List[str],
                        min_score: float = 0.3) -> List[Dict[str, Any]]:
        """根据意图过滤结果
        
        Args:
            results: 原始检索结果
            primary_intent: 主要意图
            domains: 领域列表
            min_score: 最低分数阈值
            
        Returns:
            过滤后的结果
        """
        filtered = []
        
        for result in results:
            score = result.get('intent_adjusted_score', result.get('score', 0))
            
            if score >= min_score:
                filtered.append(result)
        
        return filtered
    
    def enhance_retrieval(self,
                         results: List[Dict[str, Any]],
                         intent_info: Dict[str, Any]) -> Dict[str, Any]:
        """增强检索结果
        
        Args:
            results: 原始检索结果
            intent_info: 意图识别信息
            
        Returns:
            增强后的检索结果
        """
        primary_intent = intent_info.get('primary_intent', 'concept')
        secondary_intents = intent_info.get('secondary_intents', [])
        domains = intent_info.get('domains', [])
        complexity = intent_info.get('complexity', 'medium')
        
        config = self.get_retrieval_config(
            primary_intent, secondary_intents, domains, complexity
        )
        
        reranked_results = self.rerank_by_intent(
            results, primary_intent, secondary_intents, domains, complexity
        )
        
        filtered_results = self.filter_by_intent(
            reranked_results, primary_intent, domains, config.min_score
        )
        
        final_results = filtered_results[:config.top_k]
        
        return {
            'results': final_results,
            'retrieval_config': {
                'top_k': config.top_k,
                'min_score': config.min_score,
                'use_reranking': config.use_reranking,
                'use_query_expansion': config.use_query_expansion,
                'diversity_factor': config.diversity_factor
            },
            'intent_info': {
                'primary_intent': primary_intent,
                'secondary_intents': secondary_intents,
                'domains': domains,
                'complexity': complexity
            },
            'total_candidates': len(results),
            'filtered_count': len(filtered_results),
            'final_count': len(final_results)
        }
    
    def get_query_expansion_hints(self, 
                                  primary_intent: str,
                                  domains: List[str]) -> List[str]:
        """获取查询扩展提示词
        
        Args:
            primary_intent: 主要意图
            domains: 领域列表
            
        Returns:
            扩展提示词列表
        """
        hints = []
        
        intent_hints = {
            'concept': ['定义', '概念', '含义', '解释', '是什么'],
            'comparison': ['区别', '差异', '对比', '不同', '比较'],
            'application': ['方法', '步骤', '实现', '用法', '如何'],
            'example': ['示例', '例子', '代码', '案例', '写法'],
            'explanation': ['原因', '原理', '机制', '为什么', '理由'],
            'troubleshooting': ['解决', '修复', '错误', '问题', '处理'],
            'optimization': ['优化', '改进', '提升', '性能', '调优'],
            'syntax': ['语法', '格式', '写法', '命令', '语句'],
            'best_practice': ['最佳实践', '推荐', '规范', '建议', '标准'],
            'theory': ['理论', '原理', '算法', '证明', '推导']
        }
        
        if primary_intent in intent_hints:
            hints.extend(intent_hints[primary_intent][:3])
        
        for domain in domains[:2]:
            if domain in self.DOMAIN_KEYWORD_BOOST:
                hints.extend(self.DOMAIN_KEYWORD_BOOST[domain]['keywords'][:2])
        
        return list(set(hints))


_intent_retrieval_enhancer: Optional[IntentAwareRetrievalEnhancer] = None


def get_intent_retrieval_enhancer() -> IntentAwareRetrievalEnhancer:
    """获取意图感知检索增强器单例
    
    Returns:
        意图感知检索增强器实例
    """
    global _intent_retrieval_enhancer
    
    if _intent_retrieval_enhancer is None:
        _intent_retrieval_enhancer = IntentAwareRetrievalEnhancer()
    
    return _intent_retrieval_enhancer


def enhance_results_with_intent(results: List[Dict[str, Any]],
                                intent_info: Dict[str, Any]) -> Dict[str, Any]:
    """便捷函数：使用意图信息增强检索结果
    
    Args:
        results: 原始检索结果
        intent_info: 意图识别信息
        
    Returns:
        增强后的检索结果
    """
    return get_intent_retrieval_enhancer().enhance_retrieval(results, intent_info)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    
    enhancer = IntentAwareRetrievalEnhancer()
    
    test_results = [
        {'content': '数据库索引是一种数据结构，用于提高查询速度。', 'score': 0.85, 'metadata': {'content_type': 'definition'}},
        {'content': '创建索引的SQL语法：CREATE INDEX idx_name ON table_name(column)', 'score': 0.75, 'metadata': {'content_type': 'code'}},
        {'content': '索引的优缺点对比：优点包括提高查询速度，缺点包括增加存储空间。', 'score': 0.70, 'metadata': {'content_type': 'comparison'}},
        {'content': 'B树索引的原理是基于平衡树结构，适合范围查询。', 'score': 0.65, 'metadata': {'content_type': 'theory'}},
    ]
    
    intent_info = {
        'primary_intent': 'concept',
        'secondary_intents': ['example'],
        'domains': ['index'],
        'complexity': 'medium'
    }
    
    enhanced = enhancer.enhance_retrieval(test_results, intent_info)
    
    print("=" * 60)
    print("意图感知检索增强测试")
    print("=" * 60)
    print(f"\n意图信息: {intent_info}")
    print(f"\n检索配置: {enhanced['retrieval_config']}")
    print(f"\n增强后的结果:")
    for i, result in enumerate(enhanced['results'], 1):
        print(f"\n{i}. {result['content'][:50]}...")
        print(f"   原始分数: {result.get('score', 0):.2f}")
        print(f"   意图调整分数: {result.get('intent_adjusted_score', 0):.2f}")
        print(f"   意图权重: {result.get('intent_weight', 0):.2f}")
