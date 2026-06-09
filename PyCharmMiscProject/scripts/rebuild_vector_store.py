#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
重新构建向量存储

使用BAAI-bge-large-zh模型重新生成所有向量，修复向量质量问题
"""

import os
import sys
import shutil

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.database.memory_vector_store import MemoryVectorStore

def rebuild_vector_store():
    """重新构建向量存储"""
    print("=" * 80)
    print("重新构建向量存储")
    print("=" * 80)
    
    # 备份原有数据
    db_path = "./chroma_db"
    backup_path = "./chroma_db_backup"
    
    print("\n1. 备份原有数据...")
    if os.path.exists(db_path):
        if os.path.exists(backup_path):
            shutil.rmtree(backup_path)
        shutil.copytree(db_path, backup_path)
        print("  备份完成")
    else:
        print("  无现有数据，跳过备份")
    
    # 初始化新的向量存储
    print("\n2. 初始化新的向量存储...")
    # 使用与import_pdf_to_vector_db相同的db_path
    vector_store = MemoryVectorStore(
        db_path="./chroma_db",
        collection_name="database_course",
        embedding_model="BAAI/bge-large-zh"
    )
    
    # 清空现有数据
    print("\n3. 清空现有数据...")
    vector_store.clear_collection()
    
    # 检查是否有课程文件需要重新导入
    current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    courseware_dir = os.path.join(current_dir, "frontend", "courseware")
    
    print("\n4. 检查课程文件...")
    if os.path.exists(courseware_dir):
        pdf_files = [f for f in os.listdir(courseware_dir) if f.endswith('.pdf')]
        print(f"  找到 {len(pdf_files)} 个PDF文件")
        
        # 尝试导入课程文件
        try:
            from core.document.import_courseware_pdf import import_pdf_to_vector_db
            print("\n5. 导入课程文件...")
            success = import_pdf_to_vector_db(courseware_dir, model_name="BAAI/bge-large-zh")
            if success:
                print("  导入完成")
            else:
                print("  导入失败")
        except ImportError as e:
            print(f"  导入模块不可用: {e}")
        except Exception as e:
            print(f"  导入过程出错: {e}")
    else:
        print("  课程文件目录不存在")
    
    # 检查导入结果
    print("\n6. 检查导入结果...")
    # 重新加载数据，因为import_pdf_to_vector_db创建了新的实例
    vector_store.load()
    print(f"  文档数量: {len(vector_store.documents)}")
    print(f"  向量数量: {len(vector_store.embeddings)}")
    
    # 测试搜索
    if vector_store.documents:
        print("\n7. 测试搜索质量...")
        test_queries = [
            "什么是数据库规范化？",
            "事务的ACID特性是什么？",
            "主键和外键的区别是什么？"
        ]
        
        for query in test_queries:
            results = vector_store.similarity_search(query, top_k=3)
            if results:
                print(f"\n  查询: {query}")
                for i, result in enumerate(results, 1):
                    print(f"    结果 {i}: 相似度 = {result['similarity']:.4f}")
                    print(f"    内容: {result['content'][:100]}...")
            else:
                print(f"\n  查询: {query} - 无结果")
    
    print("\n" + "=" * 80)
    print("重新构建完成")
    print("=" * 80)

if __name__ == "__main__":
    rebuild_vector_store()
