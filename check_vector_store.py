from core.vector_db.memory_vector_store import MemoryVectorStore

# 初始化向量存储
store = MemoryVectorStore()

# 获取所有文档
docs = store.get_all_documents()
print(f'总文档数: {len(docs)}')

# 查找包含"范式"或"2NF"的文档
found_relevant = False
for doc in docs:
    content = doc.get('content', '')
    metadata = doc.get('metadata', {})
    source = metadata.get('source', '未知')
    
    if '范式' in content or '2NF' in content:
        print(f'找到相关文档: {source} - 内容: {content[:100]}...')
        found_relevant = True
    else:
        print(f'文档: {source} - 内容: {content[:50]}...')

if not found_relevant:
    print('未找到包含"范式"或"2NF"的文档')