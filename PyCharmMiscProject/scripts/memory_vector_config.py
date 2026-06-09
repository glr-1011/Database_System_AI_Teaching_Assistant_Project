
# 内存向量存储配置
# 用于替代ChromaDB，解决Python 3.7兼容性问题

import os
import sys

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

try:
    from core.database.memory_vector_store import MemoryVectorStore
    
    # 创建内存向量存储实例
    vector_store = MemoryVectorStore(
        db_path=None,  # 使用内存存储
        collection_name="database_course",
        embedding_model="BAAI/bge-large-zh"
    )
    
    print("✅ 内存向量存储初始化成功")
    print("注意: 数据不会持久化，重启后会丢失")
    
except Exception as e:
    print(f"❌ 内存向量存储初始化失败: {e}")
    print("将使用ChromaDB作为备选方案")
