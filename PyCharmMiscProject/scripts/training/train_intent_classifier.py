"""
查询意图分类模型训练脚本

功能：
1. 准备训练数据
2. 训练BERT-based意图分类模型
3. 支持多标签分类
4. 模型评估和保存
"""

import os
import json
import logging
import random
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """训练配置"""
    model_name: str = 'hfl/chinese-roberta-wwm-ext'
    max_length: int = 128
    batch_size: int = 16
    learning_rate: float = 2e-5
    num_epochs: int = 5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    output_dir: str = './models/intent_classifier'
    seed: int = 42


INTENT_TRAINING_DATA = [
    {"query": "什么是数据库索引？", "intents": ["concept"], "domains": ["index"]},
    {"query": "数据库索引的定义是什么？", "intents": ["concept"], "domains": ["index"]},
    {"query": "解释一下主键的概念", "intents": ["concept"], "domains": ["sql_basic"]},
    {"query": "什么是事务的ACID特性？", "intents": ["concept"], "domains": ["transaction"]},
    {"query": "SQL是什么意思？", "intents": ["concept"], "domains": ["sql_basic"]},
    {"query": "什么是范式？", "intents": ["concept"], "domains": ["normalization"]},
    {"query": "视图的定义是什么？", "intents": ["concept"], "domains": ["sql_basic"]},
    {"query": "什么是存储过程？", "intents": ["concept"], "domains": ["advanced_sql"]},
    {"query": "什么是触发器？", "intents": ["concept"], "domains": ["advanced_sql"]},
    {"query": "什么是游标？", "intents": ["concept"], "domains": ["advanced_sql"]},
    
    {"query": "内连接和外连接有什么区别？", "intents": ["comparison"], "domains": ["sql_query"]},
    {"query": "第一范式和第二范式的区别是什么？", "intents": ["comparison"], "domains": ["normalization"]},
    {"query": "主键和外键有什么不同？", "intents": ["comparison"], "domains": ["sql_basic"]},
    {"query": "DELETE和TRUNCATE的区别", "intents": ["comparison"], "domains": ["sql_dml"]},
    {"query": "WHERE和HAVING的区别是什么？", "intents": ["comparison"], "domains": ["sql_query"]},
    {"query": "聚集索引和非聚集索引的区别", "intents": ["comparison"], "domains": ["index"]},
    {"query": "乐观锁和悲观锁的区别", "intents": ["comparison"], "domains": ["transaction"]},
    {"query": "CHAR和VARCHAR的区别", "intents": ["comparison"], "domains": ["sql_ddl"]},
    {"query": "UNION和UNION ALL的区别", "intents": ["comparison"], "domains": ["sql_query"]},
    {"query": "视图和表的区别是什么？", "intents": ["comparison"], "domains": ["sql_basic"]},
    
    {"query": "如何创建数据库表？", "intents": ["application"], "domains": ["sql_ddl"]},
    {"query": "怎么写SQL查询语句？", "intents": ["application", "syntax"], "domains": ["sql_basic"]},
    {"query": "如何实现多表连接查询？", "intents": ["application"], "domains": ["sql_query"]},
    {"query": "怎么使用GROUP BY分组？", "intents": ["application", "syntax"], "domains": ["sql_query"]},
    {"query": "如何创建存储过程？", "intents": ["application"], "domains": ["advanced_sql"]},
    {"query": "怎么实现分页查询？", "intents": ["application"], "domains": ["sql_query"]},
    {"query": "如何使用子查询？", "intents": ["application"], "domains": ["sql_query"]},
    {"query": "怎么创建视图？", "intents": ["application"], "domains": ["sql_basic"]},
    {"query": "如何添加索引？", "intents": ["application"], "domains": ["index"]},
    {"query": "怎么实现事务控制？", "intents": ["application"], "domains": ["transaction"]},
    
    {"query": "给我一个JOIN查询的示例", "intents": ["example"], "domains": ["sql_query"]},
    {"query": "存储过程的代码示例", "intents": ["example"], "domains": ["advanced_sql"]},
    {"query": "写一个触发器的例子", "intents": ["example"], "domains": ["advanced_sql"]},
    {"query": "子查询的SQL示例", "intents": ["example"], "domains": ["sql_query"]},
    {"query": "分组统计的代码例子", "intents": ["example"], "domains": ["sql_query"]},
    {"query": "创建表的SQL示例", "intents": ["example"], "domains": ["sql_ddl"]},
    {"query": "事务处理的示例代码", "intents": ["example"], "domains": ["transaction"]},
    {"query": "索引创建的例子", "intents": ["example"], "domains": ["index"]},
    {"query": "游标使用的示例", "intents": ["example"], "domains": ["advanced_sql"]},
    {"query": "视图创建的代码示例", "intents": ["example"], "domains": ["sql_basic"]},
    
    {"query": "为什么需要数据库索引？", "intents": ["explanation"], "domains": ["index"]},
    {"query": "为什么会出现死锁？", "intents": ["explanation"], "domains": ["transaction"]},
    {"query": "为什么要进行数据库规范化？", "intents": ["explanation"], "domains": ["normalization"]},
    {"query": "为什么使用事务？", "intents": ["explanation"], "domains": ["transaction"]},
    {"query": "为什么需要主键？", "intents": ["explanation"], "domains": ["sql_basic"]},
    {"query": "为什么要使用视图？", "intents": ["explanation"], "domains": ["sql_basic"]},
    {"query": "为什么索引能提高查询速度？", "intents": ["explanation"], "domains": ["index"]},
    {"query": "为什么要使用存储过程？", "intents": ["explanation"], "domains": ["advanced_sql"]},
    {"query": "为什么需要外键约束？", "intents": ["explanation"], "domains": ["sql_basic"]},
    {"query": "为什么需要数据库备份？", "intents": ["explanation"], "domains": ["backup_recovery"]},
    
    {"query": "SQL查询报错怎么办？", "intents": ["troubleshooting"], "domains": ["sql_basic"]},
    {"query": "死锁问题如何解决？", "intents": ["troubleshooting"], "domains": ["transaction"]},
    {"query": "查询速度太慢怎么优化？", "intents": ["troubleshooting", "optimization"], "domains": ["performance"]},
    {"query": "数据库连接失败怎么处理？", "intents": ["troubleshooting"], "domains": ["sql_basic"]},
    {"query": "事务回滚失败怎么办？", "intents": ["troubleshooting"], "domains": ["transaction"]},
    {"query": "索引失效的原因是什么？", "intents": ["troubleshooting"], "domains": ["index"]},
    {"query": "主键冲突怎么解决？", "intents": ["troubleshooting"], "domains": ["sql_basic"]},
    {"query": "外键约束错误如何处理？", "intents": ["troubleshooting"], "domains": ["sql_basic"]},
    {"query": "数据库性能下降怎么排查？", "intents": ["troubleshooting", "optimization"], "domains": ["performance"]},
    {"query": "存储过程执行失败怎么办？", "intents": ["troubleshooting"], "domains": ["advanced_sql"]},
    
    {"query": "如何优化SQL查询性能？", "intents": ["optimization"], "domains": ["performance"]},
    {"query": "数据库性能优化方法", "intents": ["optimization"], "domains": ["performance"]},
    {"query": "如何提高查询效率？", "intents": ["optimization"], "domains": ["performance"]},
    {"query": "索引优化策略", "intents": ["optimization"], "domains": ["index"]},
    {"query": "数据库调优技巧", "intents": ["optimization"], "domains": ["performance"]},
    {"query": "如何减少查询响应时间？", "intents": ["optimization"], "domains": ["performance"]},
    {"query": "表结构优化方法", "intents": ["optimization"], "domains": ["database_design"]},
    {"query": "SQL语句优化建议", "intents": ["optimization"], "domains": ["performance"]},
    {"query": "数据库配置优化", "intents": ["optimization"], "domains": ["performance"]},
    {"query": "存储过程性能优化", "intents": ["optimization"], "domains": ["advanced_sql"]},
    
    {"query": "SELECT语句的语法格式", "intents": ["syntax"], "domains": ["sql_basic"]},
    {"query": "CREATE TABLE的语法", "intents": ["syntax"], "domains": ["sql_ddl"]},
    {"query": "JOIN的语法结构", "intents": ["syntax"], "domains": ["sql_query"]},
    {"query": "GROUP BY的语法规则", "intents": ["syntax"], "domains": ["sql_query"]},
    {"query": "INSERT语句怎么写？", "intents": ["syntax"], "domains": ["sql_dml"]},
    {"query": "UPDATE语句的语法", "intents": ["syntax"], "domains": ["sql_dml"]},
    {"query": "DELETE语句的格式", "intents": ["syntax"], "domains": ["sql_dml"]},
    {"query": "CREATE INDEX的语法", "intents": ["syntax"], "domains": ["index"]},
    {"query": "CREATE VIEW的语法", "intents": ["syntax"], "domains": ["sql_basic"]},
    {"query": "事务控制语句的语法", "intents": ["syntax"], "domains": ["transaction"]},
    
    {"query": "数据库设计的最佳实践", "intents": ["best_practice"], "domains": ["database_design"]},
    {"query": "索引设计的推荐做法", "intents": ["best_practice"], "domains": ["index"]},
    {"query": "SQL编码规范", "intents": ["best_practice"], "domains": ["sql_basic"]},
    {"query": "事务处理的最佳实践", "intents": ["best_practice"], "domains": ["transaction"]},
    {"query": "数据库安全最佳实践", "intents": ["best_practice"], "domains": ["security"]},
    {"query": "数据库备份策略建议", "intents": ["best_practice"], "domains": ["backup_recovery"]},
    {"query": "范式设计的推荐方法", "intents": ["best_practice"], "domains": ["normalization"]},
    {"query": "查询优化最佳实践", "intents": ["best_practice"], "domains": ["performance"]},
    {"query": "存储过程开发规范", "intents": ["best_practice"], "domains": ["advanced_sql"]},
    {"query": "数据库命名规范", "intents": ["best_practice"], "domains": ["database_design"]},
    
    {"query": "数据库范式理论", "intents": ["theory"], "domains": ["normalization"]},
    {"query": "关系代数的基本原理", "intents": ["theory"], "domains": ["theory"]},
    {"query": "事务的ACID理论", "intents": ["theory"], "domains": ["transaction"]},
    {"query": "并发控制理论", "intents": ["theory"], "domains": ["transaction"]},
    {"query": "查询优化算法", "intents": ["theory"], "domains": ["performance"]},
    {"query": "B树索引的原理", "intents": ["theory"], "domains": ["index"]},
    {"query": "关系模型理论", "intents": ["theory"], "domains": ["theory"]},
    {"query": "函数依赖理论", "intents": ["theory"], "domains": ["normalization"]},
    {"query": "数据库恢复原理", "intents": ["theory"], "domains": ["backup_recovery"]},
    {"query": "分布式数据库理论", "intents": ["theory"], "domains": ["theory"]},
    
    {"query": "如何实现复杂的多表关联查询？", "intents": ["application", "complex"], "domains": ["sql_query"]},
    {"query": "数据库性能优化和索引设计", "intents": ["optimization", "complex"], "domains": ["performance", "index"]},
    {"query": "事务并发控制和锁机制", "intents": ["theory", "complex"], "domains": ["transaction"]},
    {"query": "数据库设计规范和最佳实践", "intents": ["best_practice", "complex"], "domains": ["database_design"]},
]


class IntentDataset:
    """意图分类数据集"""
    
    INTENT_LABELS = [
        'concept', 'comparison', 'application', 'example', 'explanation',
        'troubleshooting', 'optimization', 'syntax', 'best_practice', 'theory'
    ]
    
    DOMAIN_LABELS = [
        'sql_basic', 'sql_ddl', 'sql_dml', 'sql_query', 'transaction',
        'normalization', 'index', 'security', 'backup_recovery', 'performance',
        'database_design', 'advanced_sql'
    ]
    
    def __init__(self, data: List[Dict]):
        """初始化数据集
        
        Args:
            data: 训练数据列表
        """
        self.data = data
        self.intent2id = {label: i for i, label in enumerate(self.INTENT_LABELS)}
        self.id2intent = {i: label for i, label in enumerate(self.INTENT_LABELS)}
        self.domain2id = {label: i for i, label in enumerate(self.DOMAIN_LABELS)}
        self.id2domain = {i: label for i, label in enumerate(self.DOMAIN_LABELS)}
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict:
        item = self.data[idx]
        
        intent_labels = [0.0] * len(self.INTENT_LABELS)
        for intent in item['intents']:
            if intent in self.intent2id:
                intent_labels[self.intent2id[intent]] = 1.0
        
        domain_labels = [0.0] * len(self.DOMAIN_LABELS)
        for domain in item.get('domains', []):
            if domain in self.domain2id:
                domain_labels[self.domain2id[domain]] = 1.0
        
        return {
            'query': item['query'],
            'intent_labels': intent_labels,
            'domain_labels': domain_labels
        }
    
    def get_intent_labels(self) -> List[str]:
        return self.INTENT_LABELS
    
    def get_domain_labels(self) -> List[str]:
        return self.DOMAIN_LABELS


def prepare_training_data(additional_data: Optional[List[Dict]] = None) -> IntentDataset:
    """准备训练数据
    
    Args:
        additional_data: 额外的训练数据
        
    Returns:
        意图数据集
    """
    data = INTENT_TRAINING_DATA.copy()
    
    if additional_data:
        data.extend(additional_data)
    
    random.shuffle(data)
    
    return IntentDataset(data)


def train_model(config: TrainingConfig, dataset: IntentDataset):
    """训练BERT意图分类模型
    
    Args:
        config: 训练配置
        dataset: 训练数据集
    """
    try:
        import torch
        from torch.utils.data import DataLoader, random_split
        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification,
            TrainingArguments,
            Trainer,
            DataCollatorWithPadding
        )
        from datasets import Dataset as HFDataset
    except ImportError as e:
        logger.error(f"缺少必要的依赖: {e}")
        logger.error("请安装: pip install torch transformers datasets")
        return None
    
    logger.info(f"加载预训练模型: {config.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    
    def tokenize_function(examples):
        return tokenizer(
            examples['query'],
            truncation=True,
            max_length=config.max_length,
            padding=False
        )
    
    hf_data = [{
        'query': dataset[i]['query'],
        'labels': dataset[i]['intent_labels']
    } for i in range(len(dataset))]
    
    hf_dataset = HFDataset.from_list(hf_data)
    tokenized_dataset = hf_dataset.map(tokenize_function, batched=True)
    
    train_size = int(0.8 * len(tokenized_dataset))
    val_size = len(tokenized_dataset) - train_size
    
    train_dataset, val_dataset = random_split(
        tokenized_dataset, [train_size, val_size]
    )
    
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=len(dataset.get_intent_labels()),
        problem_type="multi_label_classification"
    )
    
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        logging_dir=f"{config.output_dir}/logs",
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        seed=config.seed,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    
    logger.info("开始训练...")
    trainer.train()
    
    logger.info(f"保存模型到: {config.output_dir}")
    trainer.save_model(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    
    label_mapping = {
        'intent_labels': dataset.get_intent_labels(),
        'domain_labels': dataset.get_domain_labels()
    }
    with open(f"{config.output_dir}/label_mapping.json", 'w', encoding='utf-8') as f:
        json.dump(label_mapping, f, ensure_ascii=False, indent=2)
    
    logger.info("训练完成！")
    return trainer


def evaluate_model(model_path: str, test_queries: List[str]):
    """评估模型性能
    
    Args:
        model_path: 模型路径
        test_queries: 测试查询列表
    """
    from core.retrieval.query_intent_classifier import DeepLearningIntentClassifier
    
    classifier = DeepLearningIntentClassifier(model_type='bert', model_path=model_path)
    
    logger.info("=" * 60)
    logger.info("模型评估结果")
    logger.info("=" * 60)
    
    for query in test_queries:
        intent = classifier.classify(query)
        logger.info(f"\n查询: {query}")
        logger.info(f"  主要意图: {intent.primary_intent} (置信度: {intent.confidence:.2f})")
        logger.info(f"  次要意图: {intent.secondary_intents}")
        logger.info(f"  多标签意图: {intent.multi_label_intents}")
        logger.info(f"  相关领域: {intent.domains}")
        logger.info(f"  复杂度: {intent.complexity}")


def main():
    """主函数"""
    config = TrainingConfig(
        model_name='hfl/chinese-roberta-wwm-ext',
        max_length=128,
        batch_size=8,
        learning_rate=2e-5,
        num_epochs=5,
        output_dir='./models/intent_classifier'
    )
    
    logger.info("准备训练数据...")
    dataset = prepare_training_data()
    logger.info(f"数据集大小: {len(dataset)}")
    logger.info(f"意图标签: {dataset.get_intent_labels()}")
    logger.info(f"领域标签: {dataset.get_domain_labels()}")
    
    os.makedirs(config.output_dir, exist_ok=True)
    
    trainer = train_model(config, dataset)
    
    if trainer:
        test_queries = [
            "什么是数据库索引？",
            "内连接和外连接有什么区别？",
            "如何优化SQL查询性能？",
            "给我一个存储过程的示例代码",
            "为什么会出现死锁？"
        ]
        evaluate_model(config.output_dir, test_queries)


if __name__ == '__main__':
    main()
