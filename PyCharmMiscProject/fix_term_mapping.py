#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修复术语映射问题
添加中文到英文的映射
"""

import sys
import os
import io

# 设置标准输出为UTF-8编码
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# 补充的中文到英文映射（现有映射中缺失的）
CHINESE_TO_ENGLISH = {
    # 基础概念
    "数据库": "database",
    "关系数据库": "relational database",
    "DBMS": "database management system",
    "数据库管理系统": "database management system",
    
    # SQL相关
    "SQL": "SQL",
    "SELECT": "SELECT",
    "INSERT": "INSERT",
    "UPDATE": "UPDATE",
    "DELETE": "DELETE",
    "JOIN": "JOIN",
    "WHERE": "WHERE",
    "GROUP BY": "GROUP BY",
    "ORDER BY": "ORDER BY",
    "HAVING": "HAVING",
    "FROM": "FROM",
    "ON": "ON",
    "AS": "AS",
    "INTO": "INTO",
    "VALUES": "VALUES",
    "SET": "SET",
    "DISTINCT": "DISTINCT",
    "UNION": "UNION",
    "ALL": "ALL",
    "AND": "AND",
    "OR": "OR",
    "NOT": "NOT",
    "IN": "IN",
    "LIKE": "LIKE",
    "BETWEEN": "BETWEEN",
    "NULL": "NULL",
    "CASE": "CASE",
    "WHEN": "WHEN",
    "THEN": "THEN",
    "ELSE": "ELSE",
    "END": "END",
    "COUNT": "COUNT",
    "SUM": "SUM",
    "AVG": "AVG",
    "MAX": "MAX",
    "MIN": "MIN",
    "TOP": "TOP",
    "LIMIT": "LIMIT",
    "OFFSET": "OFFSET",
    "FETCH": "FETCH",
    "NEXT": "NEXT",
    
    # 约束相关
    "主键": "primary key",
    "外键": "foreign key",
    "约束": "constraint",
    "非空": "not null",
    "唯一": "unique",
    "检查": "check",
    "默认": "default",
    
    # 事务相关
    "事务": "transaction",
    "ACID": "ACID",
    "原子性": "atomicity",
    "一致性": "consistency",
    "隔离性": "isolation",
    "持久性": "durability",
    "隔离级别": "isolation level",
    "读未提交": "read uncommitted",
    "读已提交": "read committed",
    "可重复读": "repeatable read",
    "可串行化": "serializable",
    
    # 索引相关
    "索引": "index",
    "B树": "B-tree",
    "B树索引": "B-tree index",
    "哈希索引": "hash index",
    "聚集索引": "clustered index",
    "非聚集索引": "non-clustered index",
    "唯一索引": "unique index",
    "复合索引": "composite index",
    "覆盖索引": "covering index",
    
    # 范式相关
    "范式": "normal form",
    "规范化": "normalization",
    "第一范式": "first normal form",
    "第二范式": "second normal form",
    "第三范式": "third normal form",
    
    # 完整性相关
    "完整性": "integrity",
    "实体完整性": "entity integrity",
    "参照完整性": "referential integrity",
    "域完整性": "domain integrity",
    
    # 并发控制相关
    "锁": "lock",
    "加锁": "locking",
    "并发控制": "concurrency control",
    "死锁": "deadlock",
    "活锁": "livelock",
    "饥饿": "starvation",
    "共享锁": "shared lock",
    "排他锁": "exclusive lock",
    "意向锁": "intention lock",
    "意向共享锁": "intention shared lock",
    "意向排他锁": "intention exclusive lock",
    "共享排他锁": "shared exclusive lock",
    "两阶段锁": "two-phase locking",
    "时间戳排序": "timestamp ordering",
    "乐观并发控制": "optimistic concurrency control",
    "悲观并发控制": "pessimistic concurrency control",
    
    # 函数依赖相关
    "函数依赖": "functional dependency",
    "部分依赖": "partial dependency",
    "传递依赖": "transitive dependency",
    "多值依赖": "multivalued dependency",
    
    # 存储过程与触发器
    "触发器": "trigger",
    "存储过程": "stored procedure",
    "函数": "function",
    
    # 视图相关
    "视图": "view",
    "虚拟表": "virtual table",
    "物化视图": "materialized view",
    
    # 连接类型
    "连接": "join",
    "内连接": "inner join",
    "左连接": "left join",
    "左外连接": "left outer join",
    "右连接": "right join",
    "右外连接": "right outer join",
    "全连接": "full join",
    "全外连接": "full outer join",
    "交叉连接": "cross join",
    "自然连接": "natural join",
    
    # 高级主题
    "数据字典": "data dictionary",
    "存储引擎": "storage engine",
    "执行计划": "execution plan",
    "查询优化器": "query optimizer",
    "锁机制": "locking mechanism",
    "查询计划": "query plan",
    "分区表": "partitioned table",
    "连接池": "connection pool",
    "备份": "backup",
    "恢复": "recovery",
    "日志": "log",
    "事务日志": "transaction log",
    "检查点": "checkpoint",
    "归档日志": "archive log",
    "复制": "replication",
    "镜像": "mirroring",
    "集群": "cluster",
    "分布式数据库": "distributed database",
    "数据仓库": "data warehouse",
    "数据挖掘": "data mining",
    "OLAP": "OLAP",
    "OLTP": "OLTP",
    "ETL": "ETL",
    "元数据": "metadata",
    "数据模型": "data model",
    "ER模型": "ER model",
    "概念模型": "conceptual model",
    "逻辑模型": "logical model",
    "物理模型": "physical model",
    "关系模型": "relational model",
    "层次模型": "hierarchical model",
    "网状模型": "network model",
    "NoSQL": "NoSQL",
    "MongoDB": "MongoDB",
    "Redis": "Redis",
    "缓存": "cache",
    "索引优化": "index optimization",
    "查询优化": "query optimization",
    "性能调优": "performance tuning",
    "数据冗余": "data redundancy",
    "数据一致性": "data consistency",
    "数据完整性": "data integrity",
    "数据安全性": "data security",
    "访问控制": "access control",
    "权限管理": "privilege management",
    "加密": "encryption",
    "解密": "decryption",
    "备份恢复": "backup and recovery",
    "灾难恢复": "disaster recovery",
    "高可用性": "high availability",
    "负载均衡": "load balancing",
    "故障转移": "failover",
    "并行处理": "parallel processing",
    "分布式事务": "distributed transaction",
    "两阶段提交": "two-phase commit",
    "三阶段提交": "three-phase commit",
    "CAP定理": "CAP theorem",
    "BASE原则": "BASE principle",
    
    # 表相关
    "表": "table",
    "列": "column",
    "行": "row",
    "记录": "record",
    "字段": "field",
    "属性": "attribute",
    "元组": "tuple",
    "关系": "relation",
    "模式": "schema",
    "实例": "instance",
    
    # 操作相关
    "创建": "create",
    "删除": "delete",
    "更新": "update",
    "插入": "insert",
    "查询": "query",
    "选择": "select",
    "排序": "sort",
    "分组": "group",
    "过滤": "filter",
    "合并": "union",
    "交集": "intersection",
    "差集": "difference",
}


def load_existing_mapping():
    """加载现有的术语映射"""
    term_mapping_path = os.path.join(
        project_root, 
        "advanced_retrieval", 
        "translation_optimization", 
        "term_mapping.py"
    )
    
    with open(term_mapping_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 执行文件内容获取TERM_MAPPING
    local_vars = {}
    exec(content, globals(), local_vars)
    return local_vars['TERM_MAPPING']


def save_mapping(term_mapping):
    """保存术语映射到文件"""
    term_mapping_path = os.path.join(
        project_root, 
        "advanced_retrieval", 
        "translation_optimization", 
        "term_mapping.py"
    )
    
    # 生成新内容
    content = "TERM_MAPPING = {\n"
    
    # 将键按类型分组
    english_keys = sorted([k for k in term_mapping.keys() if '\u4e00' > k or k > '\u9fff'])
    chinese_keys = sorted([k for k in term_mapping.keys() if '\u4e00' <= k <= '\u9fff'])
    
    # 先添加英文到中文的映射
    for key in english_keys:
        value = term_mapping[key]
        content += f"    {repr(key)}: {repr(value)},\n"
    
    # 添加中文到英文的映射
    for key in chinese_keys:
        value = term_mapping[key]
        content += f"    {repr(key)}: {repr(value)},\n"
    
    content += "}\n"
    
    # 保存文件
    with open(term_mapping_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"已保存更新后的术语映射到 {term_mapping_path}")


def main():
    """主函数"""
    print("=" * 80)
    print("修复术语映射")
    print("=" * 80)
    
    # 加载现有映射
    term_mapping = load_existing_mapping()
    print("当前术语映射数量:", len(term_mapping))
    
    # 统计现有中文键的数量
    chinese_keys_count = sum(1 for key in term_mapping.keys() if '\u4e00' <= key <= '\u9fff')
    print("现有中文键数量:", chinese_keys_count)
    
    # 添加新的中文到英文映射
    added_count = 0
    for cn_term, en_term in CHINESE_TO_ENGLISH.items():
        if cn_term not in term_mapping:
            term_mapping[cn_term] = en_term
            added_count += 1
    
    print("新增中文到英文映射数量:", added_count)
    print("更新后术语映射总数:", len(term_mapping))
    
    # 保存更新
    save_mapping(term_mapping)
    
    # 验证添加结果
    print("\n验证添加的映射:")
    test_terms = ["数据库", "事务", "索引", "主键", "外键", "ACID", "SQL", "范式"]
    for term in test_terms:
        if term in term_mapping:
            print("  [找到] " + term + " -> " + term_mapping[term])
        else:
            print("  [缺失] " + term)
    
    print("\n" + "=" * 80)
    print("修复完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()
