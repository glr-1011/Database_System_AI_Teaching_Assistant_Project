#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
重新生成数据库中所有文档的关键词
"""

import sys
import os

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from core.database.dual_vector_db_manager import DualVectorDBManager


def rebuild_keywords():
    """重新生成数据库中所有文档的关键词"""
    print("=" * 80)
    print("重新生成数据库中所有文档的关键词")
    print("=" * 80)
    
    try:
        # 初始化双向量数据库管理器
        db_manager = DualVectorDBManager(db_path="./chroma_db", use_memory_store=True)
        print("DualVectorDBManager初始化成功！")
        
        # 获取统计信息
        stats = db_manager.get_stats()
        print("\n数据库统计信息:")
        print(f"主数据库: {stats['main_database']['total_documents']} 文档")
        print(f"备份数据库: {stats['backup_database']['total_documents']} 文档")
        
        # 获取所有文档
        print("\n获取所有文档...")
        documents = db_manager.get_all_documents(limit=None)  # 获取所有文档
        
        print(f"\n共 {len(documents)} 个文档需要重新生成关键词")
        
        # 更新每个文档的关键词
        updated_count = 0
        failed_count = 0
        
        for i, doc in enumerate(documents):
            doc_id = doc.get('id', '')
            content = doc.get('content', '')
            
            if content:
                # 提取新的关键词
                new_keywords = db_manager.main_db._extract_keywords_for_metadata(content)
                
                # 更新文档的元数据
                success = db_manager.update_document(
                    doc_id=doc_id,
                    metadata={'keywords': new_keywords}
                )
                
                if success:
                    updated_count += 1
                else:
                    failed_count += 1
            
            # 显示进度
            if (i + 1) % 100 == 0:
                print(f"已处理: {i + 1}/{len(documents)}")
        
        print("\n" + "=" * 60)
        print("关键词重建完成")
        print("=" * 60)
        print(f"成功更新: {updated_count} 个文档")
        print(f"更新失败: {failed_count} 个文档")
        print(f"跳过(无内容): {len(documents) - updated_count - failed_count} 个文档")
        
        # 验证更新结果
        print("\n验证更新结果...")
        sample_docs = db_manager.get_all_documents(limit=5)
        
        for i, doc in enumerate(sample_docs):
            metadata = doc.get('metadata', {})
            print(f"\n文档 {i+1}:")
            print(f"  ID: {doc.get('id', '')}")
            print(f"  关键词: {metadata.get('keywords', '无')}")
        
    except Exception as e:
        print(f"重建失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    rebuild_keywords()
