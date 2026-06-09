from core.memory_vector_store import MemoryVectorStore

vs = MemoryVectorStore(db_path='memory_db')

print("=== 搜索文档内容 ===")
print(f"总文档数: {len(vs.documents)}")
print()

# 搜索包含特定关键词的文档
keywords = ["主键", "外键", "视图", "primary key", "foreign key", "view"]

for keyword in keywords:
    print(f"\n搜索关键词: '{keyword}'")
    found = False
    for i, (doc, meta) in enumerate(zip(vs.documents, vs.metadatas)):
        if keyword in doc.lower():
            if not found:
                print(f"  找到包含该关键词的文档:")
                found = True
            print(f"    - 文档 {i+1} (第{meta.get('chapter', '?')}章, 第{meta.get('page', '?')}页)")
            print(f"      内容片段: {doc[:100]}...")
            if found and i > 2:  # 只显示前3个
                print(f"      ... (还有更多)")
                break
    
    if not found:
        print(f"  ❌ 未找到包含该关键词的文档")
