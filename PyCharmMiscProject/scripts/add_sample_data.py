"""
向向量数据库添加示例数据
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

from core.database.memory_vector_store import MemoryVectorStore


def add_sample_data():
    """添加示例数据到向量数据库"""
    print("="*60)
    print("添加示例数据到向量数据库")
    print("="*60)
    
    # 初始化向量存储
    print("\n正在初始化向量存储...")
    import os
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db_path = os.path.join(project_root, "chroma_db")
    vector_store = MemoryVectorStore(
        db_path=db_path,
        collection_name="database_course",
        embedding_model="BAAI/bge-large-zh"
    )
    print("[OK] 向量存储初始化成功")
    
    # 示例数据
    sample_documents = [
        {
            "content": "数据库是按照数据结构来组织、存储和管理数据的仓库。它是一个长期存储在计算机内的、有组织的、可共享的、统一管理的大量数据的集合。数据库管理系统（DBMS）是用于管理数据库的计算机软件。",
            "metadata": {
                "source": "database_concepts",
                "chapter": "1",
                "page": "1",
                "type": "builtin"
            }
        },
        {
            "content": "SQL（Structured Query Language）是一种用于管理关系数据库的标准编程语言。它包括数据查询（SELECT）、数据操作（INSERT、UPDATE、DELETE）、数据定义（CREATE、ALTER、DROP）和数据控制（GRANT、REVOKE）等功能。",
            "metadata": {
                "source": "sql_basics",
                "chapter": "2",
                "page": "1",
                "type": "builtin"
            }
        },
        {
            "content": "事务是数据库操作的一个逻辑单元，要么全部执行成功，要么全部回滚。事务具有ACID特性：原子性（Atomicity）、一致性（Consistency）、隔离性（Isolation）和持久性（Durability）。",
            "metadata": {
                "source": "transaction_concepts",
                "chapter": "3",
                "page": "1",
                "type": "builtin"
            }
        },
        {
            "content": "索引是数据库表中一列或多列值的排序结构，用于快速查找数据。索引可以大大提高查询性能，但会增加插入、更新和删除的开销。常见的索引类型包括B树索引、哈希索引等。",
            "metadata": {
                "source": "index_concepts",
                "chapter": "4",
                "page": "1",
                "type": "builtin"
            }
        },
        {
            "content": "COUNT函数是SQL中最常用的聚合函数之一，用于统计行数。语法：COUNT(*) 或 COUNT(column_name) 或 COUNT(DISTINCT column_name)。COUNT(*)统计所有行数，包括NULL值；COUNT(column_name)统计该列非NULL值的行数。",
            "metadata": {
                "source": "aggregate_functions",
                "chapter": "5",
                "page": "1",
                "type": "builtin"
            }
        },
        {
            "content": "JOIN是SQL中用于结合两个或多个表中数据的操作。常见的JOIN类型包括：INNER JOIN（内连接，只返回匹配的行）、LEFT JOIN（左连接，返回左表所有行和右表匹配的行）、RIGHT JOIN（右连接）、FULL OUTER JOIN（全外连接）。",
            "metadata": {
                "source": "join_operations",
                "chapter": "6",
                "page": "1",
                "type": "builtin"
            }
        },
        {
            "content": "主键（Primary Key）是表中唯一标识每一行的列或列组合。主键的值不能为空（NOT NULL）且不能重复（UNIQUE）。一个表只能有一个主键。主键用于确保数据的完整性和唯一性。",
            "metadata": {
                "source": "primary_key",
                "chapter": "7",
                "page": "1",
                "type": "builtin"
            }
        },
        {
            "content": "外键（Foreign Key）是一个表中的列，它引用另一个表的主键。外键用于建立和加强两个表数据之间的链接，确保数据的参照完整性。外键可以防止无效的数据被插入到表中。",
            "metadata": {
                "source": "foreign_key",
                "chapter": "8",
                "page": "1",
                "type": "builtin"
            }
        },
        {
            "content": "GROUP BY子句用于将查询结果按照一个或多个列进行分组，通常与聚合函数（COUNT、SUM、AVG、MAX、MIN）一起使用。HAVING子句用于对分组后的结果进行过滤，类似于WHERE子句，但HAVING可以包含聚合函数。",
            "metadata": {
                "source": "group_by",
                "chapter": "9",
                "page": "1",
                "type": "builtin"
            }
        },
        {
            "content": "数据库范式是关系数据库设计的一组规范，用于减少数据冗余和提高数据完整性。常见的范式包括：第一范式（1NF，确保每个单元格都是原子值）、第二范式（2NF，消除部分依赖）、第三范式（3NF，消除传递依赖）和BCNF（Boyce-Codd范式）。",
            "metadata": {
                "source": "database_normalization",
                "chapter": "10",
                "page": "1",
                "type": "builtin"
            }
        },
        {
            "content": "视图（View）是虚拟表，其内容由查询定义。视图不包含实际数据，而是存储查询语句。视图可以简化复杂的查询、保护数据安全（限制用户访问特定列或行）、提供数据独立性。",
            "metadata": {
                "source": "database_views",
                "chapter": "11",
                "page": "1",
                "type": "builtin"
            }
        },
        {
            "content": "存储过程（Stored Procedure）是一组为了完成特定功能的SQL语句集，经过编译后存储在数据库中。存储过程可以提高性能、减少网络流量、增强安全性。触发器（Trigger）是一种特殊的存储过程，它在特定事件（如INSERT、UPDATE、DELETE）发生时自动执行。",
            "metadata": {
                "source": "stored_procedures",
                "chapter": "12",
                "page": "1",
                "type": "builtin"
            }
        },
        {
            "content": "数据库备份是创建数据库的副本，以防止数据丢失。恢复是从备份中还原数据库。备份策略包括完全备份（备份整个数据库）、差异备份（备份自上次完全备份以来的更改）和事务日志备份（备份事务日志）。",
            "metadata": {
                "source": "backup_recovery",
                "chapter": "13",
                "page": "1",
                "type": "builtin"
            }
        },
        {
            "content": "SQL优化是提高查询性能的过程。优化方法包括：创建适当的索引、使用EXPLAIN分析查询计划、避免SELECT *、使用WHERE子句过滤数据、优化JOIN操作、使用适当的连接类型、避免子查询等。",
            "metadata": {
                "source": "sql_optimization",
                "chapter": "14",
                "page": "1",
                "type": "builtin"
            }
        },
        {
            "content": "数据库并发控制是确保多个事务同时执行时数据一致性的机制。并发问题包括脏读（读取未提交的数据）、不可重复读（同一查询返回不同结果）、幻读（查询返回不同数量的行）。隔离级别包括读未提交、读已提交、可重复读和串行化。",
            "metadata": {
                "source": "concurrency_control",
                "chapter": "15",
                "page": "1",
                "type": "builtin"
            }
        }
    ]
    
    # 添加文档
    print(f"\n正在添加 {len(sample_documents)} 个文档...")
    
    # 准备数据
    documents = [doc["content"] for doc in sample_documents]
    metadatas = [doc["metadata"] for doc in sample_documents]
    ids = [f"sample_{i}" for i in range(len(sample_documents))]
    
    # 批量添加
    try:
        success = vector_store.add_documents(documents, metadatas, ids)
        if success:
            print(f"[OK] 成功添加 {len(documents)} 个文档")
        else:
            print(f"[ERROR] 添加文档失败")
    except Exception as e:
        print(f"[ERROR] 添加文档时出错: {str(e)}")
    
    # 更新统计
    stats = vector_store.get_collection_stats()
    print(f"\n添加后统计:")
    print(f"  文档数量: {stats.get('document_count', 0)}")
    print(f"  集合名称: {stats.get('collection_name', 'unknown')}")
    
    # 测试搜索
    print("\n测试搜索功能:")
    test_queries = [
        "什么是数据库？",
        "SQL的作用是什么？",
        "什么是事务？",
        "什么是索引？",
        "COUNT函数如何使用？"
    ]
    
    for query in test_queries:
        print(f"\n查询: {query}")
        results = vector_store.similarity_search(query, top_k=3)
        
        if results:
            print(f"  找到 {len(results)} 个结果:")
            for i, result in enumerate(results):
                content = result.get('content', '')[:60]
                similarity = result.get('similarity', 0)
                source = result.get('metadata', {}).get('source', 'unknown')
                print(f"    {i+1}. 相似度: {similarity:.3f}, 来源: {source}")
                print(f"       内容: {content}...")
        else:
            print(f"  未找到相关结果")
    
    print("\n" + "="*60)
    print("数据添加完成!")
    print("="*60)
    print("下一步:")
    print("1. 重启API服务（如果正在运行）")
    print("2. 运行测试: python test_online_offline.py")
    print("="*60)


if __name__ == "__main__":
    add_sample_data()
