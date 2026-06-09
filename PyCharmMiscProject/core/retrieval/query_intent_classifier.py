"""
查询意图识别模块

使用深度学习模型识别查询意图，支持多标签分类。
功能：
1. 意图分类（概念查询、比较查询、应用查询等）
2. 多标签分类支持
3. 领域识别（SQL、数据库理论、事务等）
4. 复杂度评估
5. 检索策略推荐
"""

import os
import re
import json
import logging
from typing import List, Dict, Optional, Tuple, Set, Any
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class IntentLabel:
    """意图标签定义"""
    id: int
    name: str
    description: str
    keywords: List[str] = field(default_factory=list)
    patterns: List[str] = field(default_factory=list)


@dataclass
class QueryIntent:
    """查询意图识别结果"""
    query: str
    primary_intent: str
    intent_scores: Dict[str, float]
    secondary_intents: List[str]
    domains: List[str]
    domain_scores: Dict[str, float]
    complexity: str
    complexity_score: float
    suggested_retrieval_strategy: str
    confidence: float
    multi_label_intents: List[str] = field(default_factory=list)


class IntentTaxonomy:
    """意图分类标签体系"""
    
    QUERY_INTENTS = {
        'concept': IntentLabel(
            id=0,
            name='concept',
            description='概念定义类查询，询问某个概念的定义或解释',
            keywords=['什么是', '定义', '解释', '简述', '介绍', 'what is', 'define'],
            patterns=[r'什么是(.+?)', r'(.+?)是什么', r'(.+?)的定义', r'解释(.+?)']
        ),
        'comparison': IntentLabel(
            id=1,
            name='comparison',
            description='比较类查询，询问两个或多个概念的区别或对比',
            keywords=['区别', '不同', '差异', '对比', '比较', 'vs', 'difference', 'compare'],
            patterns=[r'(.+?)和(.+?)的区别', r'(.+?)与(.+?)的差异', r'(.+?)vs(.+?)']
        ),
        'application': IntentLabel(
            id=2,
            name='application',
            description='应用类查询，询问如何使用或实现某个功能',
            keywords=['如何', '怎么', '怎样', '如何实现', '怎么用', 'how to', 'how do'],
            patterns=[r'如何(.+?)', r'怎么(.+?)', r'怎样(.+?)', r'how to (.+?)']
        ),
        'example': IntentLabel(
            id=3,
            name='example',
            description='示例类查询，请求代码示例或具体案例',
            keywords=['示例', '例子', '案例', '代码', '写法', 'example', 'sample', 'code'],
            patterns=[r'(.+?)的例子', r'(.+?)示例', r'举例(.+?)', r'example of (.+?)']
        ),
        'explanation': IntentLabel(
            id=4,
            name='explanation',
            description='解释类查询，询问原因或原理',
            keywords=['为什么', '原因', '原理', '为何', 'why', 'reason', 'principle'],
            patterns=[r'为什么(.+?)', r'(.+?)的原因', r'(.+?)的原理', r'why (.+?)']
        ),
        'troubleshooting': IntentLabel(
            id=5,
            name='troubleshooting',
            description='故障排查类查询，解决具体问题或错误',
            keywords=['错误', '问题', '报错', '失败', '异常', 'error', 'problem', 'issue', 'fix'],
            patterns=[r'(.+?)报错', r'(.+?)失败', r'解决(.+?)问题', r'(.+?)error']
        ),
        'optimization': IntentLabel(
            id=6,
            name='optimization',
            description='优化类查询，询问性能优化或改进方法',
            keywords=['优化', '性能', '提升', '改进', 'optimize', 'performance', 'improve'],
            patterns=[r'优化(.+?)', r'(.+?)性能', r'提高(.+?)效率', r'optimize (.+?)']
        ),
        'syntax': IntentLabel(
            id=7,
            name='syntax',
            description='语法类查询，询问具体语法或命令用法',
            keywords=['语法', '命令', '语句', '写法', 'syntax', 'command', 'statement'],
            patterns=[r'(.+?)语法', r'(.+?)命令', r'(.+?)语句怎么写', r'syntax of (.+?)']
        ),
        'best_practice': IntentLabel(
            id=8,
            name='best_practice',
            description='最佳实践类查询，询问推荐做法或规范',
            keywords=['最佳实践', '推荐', '规范', '建议', 'best practice', 'recommend', 'guideline'],
            patterns=[r'(.+?)最佳实践', r'推荐(.+?)方法', r'(.+?)规范', r'best practice for (.+?)']
        ),
        'theory': IntentLabel(
            id=9,
            name='theory',
            description='理论类查询，询问理论知识或学术概念',
            keywords=['理论', '原理', '算法', '证明', '推导', 'theory', 'algorithm', 'proof'],
            patterns=[r'(.+?)理论', r'(.+?)原理', r'(.+?)算法', r'theory of (.+?)']
        )
    }
    
    DOMAIN_LABELS = {
        'sql_basic': IntentLabel(
            id=0,
            name='sql_basic',
            description='SQL基础操作（SELECT, INSERT, UPDATE, DELETE等）',
            keywords=['SELECT', 'INSERT', 'UPDATE', 'DELETE', '查询', '插入', '更新', '删除']
        ),
        'sql_ddl': IntentLabel(
            id=1,
            name='sql_ddl',
            description='数据定义语言（CREATE, ALTER, DROP等）',
            keywords=['CREATE', 'ALTER', 'DROP', '建表', '修改表', '删除表', 'DDL']
        ),
        'sql_dml': IntentLabel(
            id=2,
            name='sql_dml',
            description='数据操纵语言（INSERT, UPDATE, DELETE）',
            keywords=['INSERT', 'UPDATE', 'DELETE', 'DML', '数据操作']
        ),
        'sql_query': IntentLabel(
            id=3,
            name='sql_query',
            description='复杂查询（JOIN, 子查询, 聚合等）',
            keywords=['JOIN', '子查询', '嵌套', 'GROUP BY', 'HAVING', '聚合', '连接查询']
        ),
        'transaction': IntentLabel(
            id=4,
            name='transaction',
            description='事务处理（ACID, 并发控制, 锁等）',
            keywords=['事务', 'ACID', '并发', '锁', '死锁', '隔离级别', 'transaction', 'lock']
        ),
        'normalization': IntentLabel(
            id=5,
            name='normalization',
            description='数据库规范化（范式, 函数依赖等）',
            keywords=['范式', '规范化', '函数依赖', '1NF', '2NF', '3NF', 'BCNF', 'normalization']
        ),
        'index': IntentLabel(
            id=6,
            name='index',
            description='索引相关（索引类型, 优化等）',
            keywords=['索引', 'B树', '哈希索引', '聚簇索引', 'index', 'B-tree']
        ),
        'security': IntentLabel(
            id=7,
            name='security',
            description='数据库安全（权限, 加密等）',
            keywords=['安全', '权限', '加密', '认证', '授权', 'security', 'privilege']
        ),
        'backup_recovery': IntentLabel(
            id=8,
            name='backup_recovery',
            description='备份与恢复',
            keywords=['备份', '恢复', '日志', 'checkpoint', 'backup', 'recovery', 'restore']
        ),
        'performance': IntentLabel(
            id=9,
            name='performance',
            description='性能优化（查询优化, 执行计划等）',
            keywords=['性能', '优化', '执行计划', '查询优化', 'performance', 'optimization']
        ),
        'database_design': IntentLabel(
            id=10,
            name='database_design',
            description='数据库设计（ER模型, 概念设计等）',
            keywords=['ER图', '实体', '关系', '数据库设计', '概念设计', 'ER model', 'design']
        ),
        'advanced_sql': IntentLabel(
            id=11,
            name='advanced_sql',
            description='高级SQL特性（存储过程, 触发器, 游标等）',
            keywords=['存储过程', '触发器', '游标', '函数', 'stored procedure', 'trigger', 'cursor']
        )
    }
    
    COMPLEXITY_LEVELS = {
        'simple': IntentLabel(
            id=0,
            name='simple',
            description='简单查询，单一概念或基本操作',
            keywords=[]
        ),
        'medium': IntentLabel(
            id=1,
            name='medium',
            description='中等复杂度，涉及多个概念或中等难度操作',
            keywords=[]
        ),
        'complex': IntentLabel(
            id=2,
            name='complex',
            description='复杂查询，涉及多个领域的综合问题',
            keywords=[]
        )
    }


class DeepLearningIntentClassifier:
    """深度学习查询意图分类器
    
    支持多种后端：
    1. 基于规则的快速分类（默认，无需模型）
    2. 基于BERT的深度学习分类（需要预训练模型）
    3. 基于蒸馏模型的轻量级分类
    """
    
    def __init__(self, model_type: str = 'rule_based', model_path: Optional[str] = None):
        """初始化意图分类器
        
        Args:
            model_type: 模型类型 ('rule_based', 'bert', 'distilbert', 'textcnn')
            model_path: 模型路径（深度学习模型需要）
        """
        self.model_type = model_type
        self.model_path = model_path
        self.taxonomy = IntentTaxonomy()
        
        self._model = None
        self._tokenizer = None
        self._device = None
        
        if model_type != 'rule_based':
            self._load_model()
        else:
            logger.info("使用基于规则的意图分类器")
    
    def _load_model(self):
        """加载深度学习模型"""
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            
            self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            
            if self.model_path and os.path.exists(self.model_path):
                logger.info(f"从本地加载模型: {self.model_path}")
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                self._model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
            else:
                default_model = 'hfl/chinese-roberta-wwm-ext'
                logger.info(f"加载预训练模型: {default_model}")
                self._tokenizer = AutoTokenizer.from_pretrained(default_model)
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    default_model,
                    num_labels=len(self.taxonomy.QUERY_INTENTS),
                    problem_type="multi_label_classification"
                )
            
            self._model.to(self._device)
            self._model.eval()
            logger.info(f"模型加载完成，设备: {self._device}")
            
        except ImportError as e:
            logger.warning(f"无法加载深度学习依赖: {e}，回退到规则分类器")
            self.model_type = 'rule_based'
        except Exception as e:
            logger.warning(f"模型加载失败: {e}，回退到规则分类器")
            self.model_type = 'rule_based'
    
    def classify(self, query: str) -> QueryIntent:
        """分类查询意图
        
        Args:
            query: 查询文本
            
        Returns:
            QueryIntent对象，包含意图分类结果
        """
        if self.model_type == 'rule_based':
            return self._rule_based_classify(query)
        else:
            return self._dl_classify(query)
    
    def _rule_based_classify(self, query: str) -> QueryIntent:
        """基于规则的意图分类"""
        intent_scores = self._compute_intent_scores(query)
        domain_scores = self._compute_domain_scores(query)
        complexity_score = self._compute_complexity(query, intent_scores, domain_scores)
        
        sorted_intents = sorted(intent_scores.items(), key=lambda x: x[1], reverse=True)
        primary_intent = sorted_intents[0][0]
        
        secondary_intents = [
            intent for intent, score in sorted_intents[1:4]
            if score > 0.3
        ]
        
        multi_label_intents = [
            intent for intent, score in intent_scores.items()
            if score > 0.4
        ]
        
        sorted_domains = sorted(domain_scores.items(), key=lambda x: x[1], reverse=True)
        domains = [domain for domain, score in sorted_domains[:3] if score > 0.2]
        
        if complexity_score < 0.3:
            complexity = 'simple'
        elif complexity_score < 0.7:
            complexity = 'medium'
        else:
            complexity = 'complex'
        
        strategy = self._suggest_retrieval_strategy(
            primary_intent, domains, complexity
        )
        
        confidence = intent_scores[primary_intent]
        
        return QueryIntent(
            query=query,
            primary_intent=primary_intent,
            intent_scores=intent_scores,
            secondary_intents=secondary_intents,
            domains=domains,
            domain_scores=domain_scores,
            complexity=complexity,
            complexity_score=complexity_score,
            suggested_retrieval_strategy=strategy,
            confidence=confidence,
            multi_label_intents=multi_label_intents
        )
    
    def _dl_classify(self, query: str) -> QueryIntent:
        """使用深度学习模型进行意图分类"""
        import torch
        
        inputs = self._tokenizer(
            query,
            return_tensors='pt',
            truncation=True,
            max_length=128,
            padding=True
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self._model(**inputs)
            logits = outputs.logits
            probs = torch.sigmoid(logits)[0].cpu().numpy()
        
        intent_names = list(self.taxonomy.QUERY_INTENTS.keys())
        intent_scores = {name: float(probs[i]) for i, name in enumerate(intent_names)}
        
        domain_scores = self._compute_domain_scores(query)
        
        complexity_score = self._compute_complexity(query, intent_scores, domain_scores)
        
        sorted_intents = sorted(intent_scores.items(), key=lambda x: x[1], reverse=True)
        primary_intent = sorted_intents[0][0]
        secondary_intents = [intent for intent, score in sorted_intents[1:4] if score > 0.3]
        multi_label_intents = [intent for intent, score in intent_scores.items() if score > 0.4]
        
        sorted_domains = sorted(domain_scores.items(), key=lambda x: x[1], reverse=True)
        domains = [domain for domain, score in sorted_domains[:3] if score > 0.2]
        
        if complexity_score < 0.3:
            complexity = 'simple'
        elif complexity_score < 0.7:
            complexity = 'medium'
        else:
            complexity = 'complex'
        
        strategy = self._suggest_retrieval_strategy(primary_intent, domains, complexity)
        confidence = intent_scores[primary_intent]
        
        return QueryIntent(
            query=query,
            primary_intent=primary_intent,
            intent_scores=intent_scores,
            secondary_intents=secondary_intents,
            domains=domains,
            domain_scores=domain_scores,
            complexity=complexity,
            complexity_score=complexity_score,
            suggested_retrieval_strategy=strategy,
            confidence=confidence,
            multi_label_intents=multi_label_intents
        )
    
    def _compute_intent_scores(self, query: str) -> Dict[str, float]:
        """计算各意图的得分"""
        scores = {}
        query_lower = query.lower()
        
        for intent_name, intent_label in self.taxonomy.QUERY_INTENTS.items():
            score = 0.0
            
            for pattern in intent_label.patterns:
                if re.search(pattern, query_lower):
                    score += 0.4
            
            keyword_matches = sum(1 for kw in intent_label.keywords if kw in query_lower)
            score += min(0.3, keyword_matches * 0.1)
            
            if intent_name == 'concept' and ('什么' in query or '是什么' in query):
                score += 0.3
            elif intent_name == 'comparison' and ('区别' in query or '不同' in query or 'vs' in query_lower):
                score += 0.3
            elif intent_name == 'application' and ('如何' in query or '怎么' in query):
                score += 0.3
            elif intent_name == 'example' and ('示例' in query or '例子' in query or '代码' in query):
                score += 0.3
            
            scores[intent_name] = min(1.0, score)
        
        total = sum(scores.values())
        if total > 0:
            scores = {k: v / total for k, v in scores.items()}
        
        return scores
    
    def _compute_domain_scores(self, query: str) -> Dict[str, float]:
        """计算各领域的得分"""
        scores = {}
        query_lower = query.lower()
        
        for domain_name, domain_label in self.taxonomy.DOMAIN_LABELS.items():
            score = 0.0
            
            keyword_matches = sum(1 for kw in domain_label.keywords if kw.lower() in query_lower)
            score += min(1.0, keyword_matches * 0.25)
            
            scores[domain_name] = score
        
        total = sum(scores.values())
        if total > 0:
            scores = {k: v / total for k, v in scores.items()}
        
        return scores
    
    def _compute_complexity(self, query: str, intent_scores: Dict[str, float], 
                           domain_scores: Dict[str, float]) -> float:
        """计算查询复杂度"""
        complexity = 0.0
        
        high_intent_count = sum(1 for score in intent_scores.values() if score > 0.3)
        complexity += high_intent_count * 0.15
        
        high_domain_count = sum(1 for score in domain_scores.values() if score > 0.2)
        complexity += high_domain_count * 0.15
        
        complexity += min(0.2, len(query) / 100)
        
        if any(word in query for word in ['同时', '并且', '以及', '另外', '还有']):
            complexity += 0.15
        
        if query.count('？') > 1 or query.count('?') > 1:
            complexity += 0.1
        
        return min(1.0, complexity)
    
    def _suggest_retrieval_strategy(self, primary_intent: str, domains: List[str], 
                                    complexity: str) -> str:
        """根据意图推荐检索策略"""
        strategy_mapping = {
            'concept': 'definition_focused',
            'comparison': 'comparison_focused',
            'application': 'example_focused',
            'example': 'code_focused',
            'explanation': 'theory_focused',
            'troubleshooting': 'solution_focused',
            'optimization': 'performance_focused',
            'syntax': 'syntax_focused',
            'best_practice': 'guideline_focused',
            'theory': 'academic_focused'
        }
        
        base_strategy = strategy_mapping.get(primary_intent, 'general')
        
        if complexity == 'complex':
            base_strategy += '_comprehensive'
        elif complexity == 'simple':
            base_strategy += '_concise'
        
        if 'sql' in ''.join(domains):
            base_strategy += '_sql'
        elif 'transaction' in domains:
            base_strategy += '_transaction'
        elif 'normalization' in domains:
            base_strategy += '_theory'
        
        return base_strategy
    
    def batch_classify(self, queries: List[str]) -> List[QueryIntent]:
        """批量分类查询意图
        
        Args:
            queries: 查询列表
            
        Returns:
            意图分类结果列表
        """
        return [self.classify(query) for query in queries]


class IntentAwareQueryEnhancer:
    """意图感知的查询增强器
    
    根据识别的意图对查询进行增强，提高检索相关性
    """
    
    def __init__(self, classifier: Optional[DeepLearningIntentClassifier] = None):
        """初始化查询增强器
        
        Args:
            classifier: 意图分类器实例
        """
        self.classifier = classifier or DeepLearningIntentClassifier()
        
        self.intent_weight_map = {
            'concept': {'definition': 1.5, 'explanation': 1.3, 'example': 0.8},
            'comparison': {'difference': 1.5, 'comparison': 1.4, 'feature': 1.2},
            'application': {'example': 1.5, 'tutorial': 1.4, 'code': 1.3},
            'example': {'code': 1.6, 'example': 1.5, 'sample': 1.4},
            'explanation': {'reason': 1.5, 'principle': 1.4, 'theory': 1.3},
            'troubleshooting': {'solution': 1.6, 'error': 1.5, 'fix': 1.4},
            'optimization': {'performance': 1.5, 'optimize': 1.4, 'improve': 1.3},
            'syntax': {'syntax': 1.6, 'command': 1.5, 'statement': 1.4},
            'best_practice': {'guideline': 1.5, 'recommend': 1.4, 'best': 1.3},
            'theory': {'theory': 1.5, 'algorithm': 1.4, 'proof': 1.3}
        }
        
        self.domain_keyword_map = {
            'sql_basic': ['SELECT', 'FROM', 'WHERE', '查询', '基本'],
            'sql_ddl': ['CREATE', 'ALTER', 'DROP', '表结构', '定义'],
            'sql_dml': ['INSERT', 'UPDATE', 'DELETE', '数据操作'],
            'sql_query': ['JOIN', '子查询', 'GROUP BY', '连接', '聚合'],
            'transaction': ['事务', 'ACID', '并发', '锁', '隔离'],
            'normalization': ['范式', '规范化', '函数依赖', 'NF'],
            'index': ['索引', 'B树', '哈希', 'index'],
            'security': ['安全', '权限', '加密', '认证'],
            'backup_recovery': ['备份', '恢复', '日志', 'checkpoint'],
            'performance': ['性能', '优化', '执行计划', '调优'],
            'database_design': ['ER图', '实体', '关系', '设计'],
            'advanced_sql': ['存储过程', '触发器', '游标', '函数']
        }
    
    def enhance_query(self, query: str) -> Dict[str, Any]:
        """增强查询
        
        Args:
            query: 原始查询
            
        Returns:
            增强后的查询信息
        """
        import re
        
        intent = self.classifier.classify(query)
        
        expanded_keywords = self._expand_by_intent(query, intent)
        
        domain_keywords = self._expand_by_domain(query, intent.domains)
        
        all_keywords = list(set(expanded_keywords + domain_keywords))
        
        retrieval_params = self._get_retrieval_params(intent)
        
        return {
            'original_query': query,
            'intent': intent,
            'expanded_keywords': all_keywords,
            'retrieval_params': retrieval_params,
            'suggested_strategy': intent.suggested_retrieval_strategy
        }
    
    def _expand_by_intent(self, query: str, intent: QueryIntent) -> List[str]:
        """根据意图扩展关键词"""
        keywords = []
        
        intent_keywords = {
            'concept': ['定义', '概念', '含义', '解释', 'definition'],
            'comparison': ['区别', '差异', '对比', '不同', 'difference'],
            'application': ['方法', '步骤', '实现', '用法', 'how to'],
            'example': ['示例', '例子', '代码', '案例', 'example'],
            'explanation': ['原因', '原理', '机制', 'why', 'reason'],
            'troubleshooting': ['解决', '修复', '错误', '问题', 'solution'],
            'optimization': ['优化', '改进', '提升', 'optimize', 'improve'],
            'syntax': ['语法', '格式', '写法', 'syntax', 'format'],
            'best_practice': ['最佳实践', '推荐', '规范', 'best practice'],
            'theory': ['理论', '原理', '算法', 'theory', 'algorithm']
        }
        
        if intent.primary_intent in intent_keywords:
            keywords.extend(intent_keywords[intent.primary_intent])
        
        for sec_intent in intent.secondary_intents:
            if sec_intent in intent_keywords:
                keywords.extend(intent_keywords[sec_intent][:2])
        
        return keywords
    
    def _expand_by_domain(self, query: str, domains: List[str]) -> List[str]:
        """根据领域扩展关键词"""
        keywords = []
        
        for domain in domains:
            if domain in self.domain_keyword_map:
                keywords.extend(self.domain_keyword_map[domain][:3])
        
        return keywords
    
    def _get_retrieval_params(self, intent: QueryIntent) -> Dict[str, Any]:
        """获取检索参数建议"""
        params = {
            'top_k': 10,
            'min_score': 0.5,
            'rerank': True,
            'expand_query': True
        }
        
        if intent.complexity == 'complex':
            params['top_k'] = 15
            params['min_score'] = 0.4
        elif intent.complexity == 'simple':
            params['top_k'] = 5
            params['min_score'] = 0.6
        
        if intent.primary_intent == 'example':
            params['code_weight'] = 1.5
        elif intent.primary_intent == 'concept':
            params['definition_weight'] = 1.5
        elif intent.primary_intent == 'comparison':
            params['comparison_weight'] = 1.5
        
        return params


_intent_classifier_instance: Optional[DeepLearningIntentClassifier] = None
_query_enhancer_instance: Optional[IntentAwareQueryEnhancer] = None


def get_intent_classifier(model_type: str = 'rule_based', 
                          model_path: Optional[str] = None) -> DeepLearningIntentClassifier:
    """获取意图分类器单例
    
    Args:
        model_type: 模型类型
        model_path: 模型路径
        
    Returns:
        意图分类器实例
    """
    global _intent_classifier_instance
    
    if _intent_classifier_instance is None:
        _intent_classifier_instance = DeepLearningIntentClassifier(model_type, model_path)
    
    return _intent_classifier_instance


def get_query_enhancer() -> IntentAwareQueryEnhancer:
    """获取查询增强器单例
    
    Returns:
        查询增强器实例
    """
    global _query_enhancer_instance
    
    if _query_enhancer_instance is None:
        _query_enhancer_instance = IntentAwareQueryEnhancer(get_intent_classifier())
    
    return _query_enhancer_instance


def classify_query_intent(query: str) -> QueryIntent:
    """便捷函数：分类查询意图
    
    Args:
        query: 查询文本
        
    Returns:
        意图分类结果
    """
    return get_intent_classifier().classify(query)


def enhance_query_with_intent(query: str) -> Dict[str, Any]:
    """便捷函数：意图感知的查询增强
    
    Args:
        query: 查询文本
        
    Returns:
        增强后的查询信息
    """
    return get_query_enhancer().enhance_query(query)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    
    classifier = DeepLearningIntentClassifier()
    
    test_queries = [
        "什么是数据库索引？",
        "内连接和外连接有什么区别？",
        "如何优化SQL查询性能？",
        "给我一个存储过程的示例代码",
        "为什么会出现死锁？",
        "第一范式和第二范式的区别是什么？",
        "怎么写一个复杂的嵌套查询？"
    ]
    
    print("=" * 60)
    print("查询意图识别测试")
    print("=" * 60)
    
    for query in test_queries:
        intent = classifier.classify(query)
        print(f"\n查询: {query}")
        print(f"  主要意图: {intent.primary_intent} (置信度: {intent.confidence:.2f})")
        print(f"  次要意图: {intent.secondary_intents}")
        print(f"  多标签意图: {intent.multi_label_intents}")
        print(f"  相关领域: {intent.domains}")
        print(f"  复杂度: {intent.complexity}")
        print(f"  推荐策略: {intent.suggested_retrieval_strategy}")
