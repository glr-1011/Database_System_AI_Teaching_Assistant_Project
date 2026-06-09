#!/usr/bin/env python3
"""
为现有向量数据库生成文档描述

功能：
1. 加载现有向量数据库
2. 为每个文档生成简短描述
3. 将描述保存到单独的JSON文件
4. 不需要重建向量数据库

使用方法：
    python scripts/generate_document_descriptions.py
"""

import os
import sys
import json
import time
from datetime import datetime

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from core.database.memory_vector_store import MemoryVectorStore


def generate_description(content: str, max_length: int = 150) -> str:
    """为文档内容生成描述
    
    策略：
    1. 提取前几句作为描述
    2. 尝试在句子边界截断
    3. 限制最大长度
    4. 改进的句子边界检测
    
    Args:
        content: 文档内容
        max_length: 最大长度
        
    Returns:
        生成的描述
    """
    # 去除多余空白
    content = content.strip()
    
    # 如果内容很短，直接返回
    if len(content) <= max_length:
        return content
    
    # 改进的句子边界检测
    # 支持中英文句子分隔符
    sentence_enders = ['。', '！', '？', '.', '!', '?']
    
    # 分段处理
    paragraphs = content.split('\n')
    if paragraphs:
        content = paragraphs[0]  # 使用第一段作为描述的基础
    
    # 方法1：尝试找到合适的句子边界
    best_cut_pos = -1
    
    # 从前往后寻找句子边界
    for i, char in enumerate(content):
        if char in sentence_enders:
            # 确保句子长度合适
            if 30 <= i < max_length - 10:
                best_cut_pos = i
                break
    
    # 如果找到合适的句子边界
    if best_cut_pos != -1:
        return content[:best_cut_pos + 1].strip()
    
    # 方法2：如果没有找到合适的句子边界，尝试分段
    # 寻找逗号、分号等次要分隔符
    secondary_enders = [',', '，', ';', '；', ':', '：']
    for i in range(min(max_length - 10, len(content) - 1), 30, -1):
        if i < len(content) and content[i] in secondary_enders:
            return content[:i + 1].strip()
    
    # 方法3：如果还是不行，在单词边界截断
    # 从max_length处向前寻找空格
    if len(content) > max_length:
        for i in range(max_length, max(max_length - 20, 30), -1):
            if i < len(content) and content[i].isspace():
                return content[:i].strip() + '...'
    
    # 方法4：最后的选择，直接截断
    description = content[:max_length].strip()
    
    # 确保描述不以不完整的词结尾
    if description and not description[-1].isalnum():
        description = description[:-1].strip()
    
    # 如果描述太短，添加省略号
    if len(description) < 30:
        description = content[:max_length].strip() + '...'
    
    return description


def extract_keywords_from_content(content: str, max_keywords: int = 5) -> list:
    """从内容中提取关键词
    
    Args:
        content: 文档内容
        max_keywords: 最大关键词数量
        
    Returns:
        关键词列表
    """
    # 数据库领域关键词
    db_keywords = [
        '数据库', 'database', 'DBMS', 'SQL', '关系', 'relation',
        '表', 'table', '索引', 'index', '查询', 'query',
        '事务', 'transaction', 'ACID', '范式', 'normal form',
        '主键', 'primary key', '外键', 'foreign key',
        '视图', 'view', '触发器', 'trigger', '存储过程', 'stored procedure',
        '并发', 'concurrency', '锁', 'lock', '死锁', 'deadlock',
        '恢复', 'recovery', '备份', 'backup', '日志', 'log',
        '规范化', 'normalization', '函数依赖', 'functional dependency',
        'B树', 'B-tree', '哈希', 'hash', '聚簇', 'cluster',
        '完整性', 'integrity', '约束', 'constraint',
        '实体', 'entity', '属性', 'attribute', '联系', 'relationship',
        'E-R', 'ER', '模式', 'schema', '实例', 'instance',
        'SELECT', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'DROP', 'ALTER',
        'JOIN', 'INNER', 'OUTER', 'LEFT', 'RIGHT', 'GROUP BY', 'ORDER BY',
        'WHERE', 'HAVING', 'DISTINCT', 'UNION', 'INTERSECT', 'EXCEPT'
    ]
    
    content_lower = content.lower()
    found_keywords = []
    
    for keyword in db_keywords:
        if keyword.lower() in content_lower:
            found_keywords.append(keyword)
            if len(found_keywords) >= max_keywords:
                break
    
    return found_keywords


def generate_all_descriptions(db_path: str = "./memory_db", 
                              collection_name: str = "database_course",
                              output_file: str = None):
    """为所有文档生成描述
    
    Args:
        db_path: 数据库路径
        collection_name: 集合名称
        output_file: 输出文件路径
    """
    print("="*80)
    print("为现有向量数据库生成文档描述")
    print("="*80)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 加载向量数据库
    print(f"\n正在加载向量数据库: {db_path}")
    vector_store = MemoryVectorStore(
        db_path=db_path,
        collection_name=collection_name
    )
    
    # 获取统计信息
    stats = vector_store.get_collection_stats()
    doc_count = stats.get('document_count', 0)
    print(f"文档数量: {doc_count}")
    
    if doc_count == 0:
        print("错误: 数据库中没有文档")
        return
    
    # 生成描述
    print(f"\n正在为 {doc_count} 个文档生成描述...")
    descriptions = {}
    keywords_map = {}
    
    start_time = time.time()
    
    for i in range(doc_count):
        if i >= len(vector_store.documents):
            break
        
        doc_id = vector_store.ids[i] if i < len(vector_store.ids) else f"doc_{i}"
        content = vector_store.documents[i]
        metadata = vector_store.metadatas[i] if i < len(vector_store.metadatas) else {}
        
        # 生成描述
        description = generate_description(content)
        descriptions[doc_id] = description
        
        # 提取关键词
        keywords = extract_keywords_from_content(content)
        keywords_map[doc_id] = keywords
        
        # 显示进度
        if (i + 1) % 100 == 0 or i == doc_count - 1:
            progress = (i + 1) / doc_count * 100
            elapsed = time.time() - start_time
            eta = elapsed / (i + 1) * (doc_count - i - 1)
            print(f"  进度: {i+1}/{doc_count} ({progress:.1f}%) - "
                  f"已用时间: {elapsed:.1f}s - 预计剩余: {eta:.1f}s")
    
    # 保存到文件
    if output_file is None:
        output_file = os.path.join(db_path, "document_descriptions.json")
    
    output_data = {
        'generated_at': datetime.now().isoformat(),
        'document_count': len(descriptions),
        'descriptions': descriptions,
        'keywords': keywords_map
    }
    
    print(f"\n正在保存描述到: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    # 显示示例
    print("\n描述示例:")
    for i, (doc_id, desc) in enumerate(list(descriptions.items())[:3]):
        print(f"\n文档 {i+1} (ID: {doc_id}):")
        print(f"  描述: {desc[:100]}...")
        print(f"  关键词: {keywords_map.get(doc_id, [])}")
    
    # 统计信息
    total_time = time.time() - start_time
    print("\n" + "="*80)
    print("生成完成")
    print("="*80)
    print(f"总文档数: {len(descriptions)}")
    print(f"总耗时: {total_time:.2f}秒")
    print(f"平均每个文档: {total_time/len(descriptions):.4f}秒")
    print(f"输出文件: {output_file}")
    print(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


def load_descriptions(db_path: str = "./memory_db") -> dict:
    """加载已生成的描述
    
    Args:
        db_path: 数据库路径
        
    Returns:
        描述字典
    """
    desc_file = os.path.join(db_path, "document_descriptions.json")
    
    if not os.path.exists(desc_file):
        print(f"描述文件不存在: {desc_file}")
        return {}
    
    with open(desc_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    return data.get('descriptions', {})


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='为现有向量数据库生成文档描述')
    parser.add_argument('--db-path', type=str, default='./memory_db',
                       help='向量数据库路径')
    parser.add_argument('--collection', type=str, default='database_course',
                       help='集合名称')
    parser.add_argument('--output', type=str, default=None,
                       help='输出文件路径')
    
    args = parser.parse_args()
    
    generate_all_descriptions(
        db_path=args.db_path,
        collection_name=args.collection,
        output_file=args.output
    )
