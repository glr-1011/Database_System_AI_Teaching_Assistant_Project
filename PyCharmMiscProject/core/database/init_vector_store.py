"""
向量数据库初始化脚本
初始化MemoryVectorStore并加载课程资料
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from core.database.memory_vector_store import MemoryVectorStore
from core.document.document_processor import DocumentProcessor


def init_vector_store():
    """初始化向量数据库"""
    print("="*60)
    print("向量数据库初始化")
    print("="*60)
    
    # 配置
    # 使用项目内的chroma_db路径（包含main.pkl和backup.pkl）
    project_root = Path(__file__).parent.parent.parent
    db_path = str(project_root / "chroma_db")
    collection_name = "database_course"
    embedding_model = "BAAI/bge-m3"
    
    print(f"\n配置:")
    print(f"  数据库路径: {db_path}")
    print(f"  集合名称: {collection_name}")
    print(f"  嵌入模型: {embedding_model}")
    
    # 创建向量存储
    print(f"\n正在初始化向量存储...")
    try:
        vector_store = MemoryVectorStore(
            db_path=db_path,
            collection_name=collection_name,
            embedding_model=embedding_model
        )
        print("OK 向量存储初始化成功")
    except Exception as e:
        print(f"ERROR 向量存储初始化失败: {str(e)}")
        return False
    
    # 检查是否有数据
    stats = vector_store.get_collection_stats()
    print(f"\n当前统计:")
    print(f"  文档数量: {stats.get('document_count', 0)}")
    print(f"  集合名称: {stats.get('collection_name', 'unknown')}")
    
    if stats.get('document_count', 0) > 0:
        print("\nOK 向量数据库已包含数据")
        print("  无需重新初始化")
        return True
    
    # 尝试从ChromaDB迁移数据
    print("\n尝试从ChromaDB迁移数据...")
    chroma_db_path = db_path  # 使用相同的数据库路径
    
    if Path(chroma_db_path).exists():
        print(f"[OK] 找到ChromaDB数据: {chroma_db_path}")
        
        # 检查元数据文件（支持多种命名格式）
        metadata_file = None
        data_file = None
        
        # 尝试多种文件名，优先选择数据量最大的
        possible_files = []
        possible_names = ["database_course", "main", "backup"]
        for name in possible_names:
            data_path = Path(chroma_db_path) / f"{name}.pkl"
            if data_path.exists():
                file_size = data_path.stat().st_size
                # 检查是否有对应的metadata文件
                meta_path = Path(chroma_db_path) / f"{name}_metadata.json"
                has_meta = meta_path.exists()
                possible_files.append({"name": name, "meta_path": meta_path if has_meta else None, "data_path": data_path, "size": file_size})
                print(f"[INFO] 发现数据文件: {name}.pkl ({file_size/1024/1024:.2f} MB)")
        
        # 选择数据量最大的文件
        if possible_files:
            # 按文件大小排序，选择最大的
            possible_files.sort(key=lambda x: x["size"], reverse=True)
            best_file = possible_files[0]
            metadata_file = best_file["meta_path"]
            data_file = best_file["data_path"]
            print(f"[OK] 选择最大的数据文件: {best_file['name']}.pkl ({best_file['size']/1024/1024:.2f} MB)")
        
        if data_file:
            print("  正在迁移数据...")
            
            try:
                import json
                import pickle
                
                # 读取数据（main.pkl包含完整的数据结构）
                with open(data_file, 'rb') as f:
                    documents_data = pickle.load(f)
                
                # main.pkl是一个字典，包含documents, metadatas, ids, embeddings等
                if isinstance(documents_data, dict):
                    documents = documents_data.get('documents', [])
                    metadatas = documents_data.get('metadatas', [])
                    ids = documents_data.get('ids', [])
                    
                    print(f"  找到 {len(documents)} 个文档")
                    
                    # 验证数据完整性
                    if len(documents) == len(metadatas) == len(ids):
                        print("  数据格式正确，开始添加...")
                        
                        # 分批添加（每批100个）
                        batch_size = 100
                        total_docs = len(documents)
                        success_count = 0
                        
                        for i in range(0, total_docs, batch_size):
                            batch_docs = documents[i:i+batch_size]
                            batch_metas = metadatas[i:i+batch_size]
                            batch_ids = ids[i:i+batch_size]
                            
                            try:
                                vector_store.add_documents(batch_docs, batch_metas, batch_ids)
                                success_count += len(batch_docs)
                                print(f"  进度: {min(i+batch_size, total_docs)}/{total_docs}")
                            except Exception as e:
                                print(f"  警告: 批次 {i//batch_size} 添加失败: {str(e)}")
                        
                        print(f"[OK] 成功迁移 {success_count}/{total_docs} 个文档")
                    else:
                        print(f"  警告: 数据不完整 - 文档数:{len(documents)}, 元数据数:{len(metadatas)}, ID数:{len(ids)}")
                        success_count = 0
                else:
                    # 旧格式：列表
                    success_count = 0
                    docs_to_add = []
                    metas_to_add = []
                    ids_to_add = []
                    
                    for i, doc_data in enumerate(documents_data):
                        try:
                            content = doc_data.get('content', '')
                            metadata = doc_data.get('metadata', {})
                            doc_id = doc_data.get('id', f'doc_{i}')
                            
                            docs_to_add.append(content)
                            metas_to_add.append(metadata)
                            ids_to_add.append(doc_id)
                            
                            if (i + 1) % 100 == 0:
                                print(f"  进度: {i+1}/{len(documents_data)}")
                        
                        except Exception as e:
                            print(f"  警告: 文档 {i} 添加失败: {str(e)}")
                    
                    if docs_to_add:
                        vector_store.add_documents(docs_to_add, metas_to_add, ids_to_add)
                        success_count = len(docs_to_add)
                    
                    print(f"[OK] 成功迁移 {success_count}/{len(documents_data)} 个文档")
                
                # 更新统计
                stats = vector_store.get_collection_stats()
                print(f"\n迁移后统计:")
                print(f"  文档数量: {stats.get('document_count', 0)}")
                
                return True
            
            except Exception as e:
                print(f"[FAIL] 数据迁移失败: {str(e)}")
                print("  将使用空数据库")
        else:
            print("[FAIL] 未找到课程数据文件")
            print("  将使用空数据库")
    else:
        print(f"[FAIL] ChromaDB路径不存在: {chroma_db_path}")
        print("  将使用空数据库")
    
    # 添加示例数据（如果数据库为空）
    print("\n添加示例数据...")
    sample_documents = [
        {
            "content": "数据库是按照数据结构来组织、存储和管理数据的仓库。它是一个长期存储在计算机内的、有组织的、可共享的、统一管理的大量数据的集合。",
            "metadata": {
                "source": "database_concepts",
                "chapter": "1",
                "page": "1",
                "type": "builtin"
            }
        },
        {
            "content": "SQL（Structured Query Language）是一种用于管理关系数据库的标准编程语言。它包括数据查询、数据操作、数据定义和数据控制等功能。",
            "metadata": {
                "source": "sql_basics",
                "chapter": "2",
                "page": "1",
                "type": "builtin"
            }
        },
        {
            "content": "事务是数据库操作的一个逻辑单元，要么全部执行成功，要么全部回滚。事务具有ACID特性：原子性、一致性、隔离性和持久性。",
            "metadata": {
                "source": "transaction_concepts",
                "chapter": "3",
                "page": "1",
                "type": "builtin"
            }
        },
        {
            "content": "索引是数据库表中一列或多列值的排序结构，用于快速查找数据。索引可以大大提高查询性能，但会增加插入、更新和删除的开销。",
            "metadata": {
                "source": "index_concepts",
                "chapter": "4",
                "page": "1",
                "type": "builtin"
            }
        },
        {
            "content": "COUNT函数是SQL中最常用的聚合函数之一，用于统计行数。语法：COUNT(*) 或 COUNT(column_name) 或 COUNT(DISTINCT column_name)。",
            "metadata": {
                "source": "aggregate_functions",
                "chapter": "5",
                "page": "1",
                "type": "builtin"
            }
        }
    ]
    
    try:
        documents = []
        metadatas = []
        ids = []
        
        for i, doc in enumerate(sample_documents):
            documents.append(doc["content"])
            metadatas.append(doc["metadata"])
            ids.append(f"sample_{i}")
        
        vector_store.add_documents(documents, metadatas, ids)
        print(f"[OK] 成功添加 {len(sample_documents)} 个示例文档")
        
        # 更新统计
        stats = vector_store.get_collection_stats()
        print(f"\n最终统计:")
        print(f"  文档数量: {stats.get('document_count', 0)}")
        
        return True
    
    except Exception as e:
        print(f"[FAIL] 添加示例数据失败: {str(e)}")
        return False


def test_vector_store():
    """测试向量存储"""
    print("\n" + "="*60)
    print("测试向量存储")
    print("="*60)
    
    try:
        from core.database.memory_vector_store import MemoryVectorStore
        
        vector_store = MemoryVectorStore(
            db_path="./chroma_db",
            collection_name="database_course"
        )
        
        # 测试搜索
        test_queries = [
            "什么是数据库？",
            "SQL的作用是什么？",
            "什么是事务？"
        ]
        
        for query in test_queries:
            print(f"\n查询: {query}")
            results = vector_store.similarity_search(query, top_k=3)
            
            print(f"  找到 {len(results)} 个结果:")
            for i, result in enumerate(results):
                content = result.get('content', '')[:50]
                similarity = result.get('similarity', 0)
                print(f"    {i+1}. 相似度: {similarity:.3f}, 内容: {content}...")
        
        return True
    
    except Exception as e:
        print(f"[FAIL] 测试失败: {str(e)}")
        return False


def main():
    """主函数"""
    print("\n" + "="*60)
    print("向量数据库初始化工具")
    print("="*60)
    
    # 初始化向量存储
    success = init_vector_store()
    
    if success:
        # 测试向量存储
        test_vector_store()
        
        print("\n" + "="*60)
        print("初始化完成!")
        print("="*60)
        print("下一步:")
        print("1. 重启API服务")
        print("2. 运行测试: python test_online_offline.py")
        print("="*60)
    else:
        print("\n[FAIL] 初始化失败")
        print("请检查错误信息并重试")


if __name__ == "__main__":
    main()
