"""
清空并重建向量数据库
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.database.memory_vector_store import MemoryVectorStore
from core.document.import_courseware_pdf import import_pdf_to_vector_db


def clear_and_rebuild():
    """清空并重建向量数据库"""
    print("=" * 80)
    print("清空并重建向量数据库")
    print("=" * 80)
    
    # 1. 初始化向量存储
    vector_store = MemoryVectorStore()
    
    # 2. 清空数据库
    print("\n清空现有数据库...")
    result = vector_store.clear_collection()
    if result:
        print("数据库已清空")
        # 强制保存并重新加载以确保数据被清空
        print("等待数据保存...")
        import time
        time.sleep(2)
        
        # 创建新的实例来验证清空
        vector_store_check = MemoryVectorStore()
        if len(vector_store_check.get_all_documents()) == 0:
            print("✓ 数据库已成功清空")
        else:
            print(f"✗ 数据库未清空，仍有 {len(vector_store_check.get_all_documents())} 个文档")
    else:
        print("数据库清空失败")
        return False
    
    # 3. 重新导入课件
    print("\n重新导入课件...")
    pdf_directory = r"c:\Users\churi\OneDrive\Desktop\北京交通大学\大创\PyCharmMiscProject\frontend\courseware"
    
    if not os.path.exists(pdf_directory):
        print(f"错误: 目录不存在: {pdf_directory}")
        return False
    
    success = import_pdf_to_vector_db(pdf_directory)
    
    if success:
        print("\n重建完成！")
        print("现在向量数据库应该包含正确的元数据")
    else:
        print("\n重建失败！")
    
    return success


if __name__ == "__main__":
    success = clear_and_rebuild()
    sys.exit(0 if success else 1)