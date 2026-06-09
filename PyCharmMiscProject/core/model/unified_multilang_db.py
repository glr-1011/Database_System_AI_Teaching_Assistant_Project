import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.document.document_processor import DocumentProcessor
from core.database.vector_db_manager import VectorDBManager

print("=" * 80)
print("创建统一的多语言向量数据库（使用BAAI/bge-m3模型）")
print("=" * 80)

# 1. 初始化统一的多语言向量数据库
unified_db = VectorDBManager(
    db_path="./unified_db",
    collection_name="database_course_multilang",
    embedding_model="BAAI/bge-m3",  # 使用多语言模型
    use_default_embedding=False,
    use_memory_store=True
)

# 2. 初始化文档处理器
processor = DocumentProcessor()

# 3. 导入中文PDF文件
print("\n导入中文PDF文件...")
chinese_pdf_directory = r"c:\Users\churi\OneDrive\Desktop\北京交通大学\大创\材料\基础材料\课件pdf版\课件\无页眉版"
chinese_pdf_files = processor.get_pdf_files_from_directory(chinese_pdf_directory)
print(f"找到 {len(chinese_pdf_files)} 个中文PDF文件")

chinese_success = 0
for pdf_file in chinese_pdf_files:
    try:
        result = processor.process_pdf(pdf_file, "数据库系统")
        if result['status'] == 'success':
            # 添加语言标识
            for chunk in result['chunks']:
                chunk['metadata']['language'] = 'zh'
                chunk['metadata']['source_type'] = 'chinese_courseware'
            
            unified_db.add_document(
                filename=result['filename'],
                file_path=result['file_path'],
                chunks=result['chunks'],
                metadata=result['metadata']
            )
            chinese_success += 1
            print(f"  ✅ {os.path.basename(pdf_file)}")
    except Exception as e:
        print(f"  ❌ {os.path.basename(pdf_file)}: {e}")

print(f"成功导入 {chinese_success} 个中文PDF文件")

# 4. 导入英文PDF文件
print("\n导入英文PDF文件...")
english_pdf_directory = r"c:\Users\churi\OneDrive\Desktop\北京交通大学\大创\frontend\courseware"
english_pdf_files = processor.get_pdf_files_from_directory(english_pdf_directory)
print(f"找到 {len(english_pdf_files)} 个英文PDF文件")

english_success = 0
for pdf_file in english_pdf_files:
    try:
        result = processor.process_pdf(pdf_file, "Database Systems")
        if result['status'] == 'success':
            # 添加语言标识
            for chunk in result['chunks']:
                chunk['metadata']['language'] = 'en'
                chunk['metadata']['source_type'] = 'english_courseware'
            
            unified_db.add_document(
                filename=result['filename'],
                file_path=result['file_path'],
                chunks=result['chunks'],
                metadata=result['metadata']
            )
            english_success += 1
            print(f"  ✅ {os.path.basename(pdf_file)}")
    except Exception as e:
        print(f"  ❌ {os.path.basename(pdf_file)}: {e}")

print(f"成功导入 {english_success} 个英文PDF文件")

# 5. 验证统一数据库
print("\n" + "=" * 80)
print("验证统一的多语言数据库")
print("=" * 80)

stats = unified_db.get_stats()
print(f"总文档数: {stats['total_documents']}")
print(f"嵌入模型: {stats['embedding_model']}")
print(f"数据库路径: {stats['db_path']}")

# 6. 测试多语言搜索
print("\n" + "=" * 80)
print("测试多语言搜索功能")
print("=" * 80)

test_queries = [
    ("中文查询", "数据库事务的ACID特性"),
    ("英文查询", "database transaction ACID properties"),
    ("混合查询", "索引优化 index optimization")
]

for query_type, query in test_queries:
    print(f"\n{query_type}: {query}")
    results = unified_db.search(query, top_k=3)
    
    if results:
        for i, result in enumerate(results):
            print(f"  结果 {i+1}:")
            print(f"    相似度: {result.get('similarity_score', 0):.4f}")
            print(f"    课件名: {result.get('filename', '未知')}")
            
            metadata = result.get('metadata', {})
            print(f"    语言: {metadata.get('language', '未知')}")
            print(f"    来源类型: {metadata.get('source_type', '未知')}")
            print(f"    章节: {result.get('chapter', '未知')}")
            print(f"    页码: {result.get('page', '未知')}")
            
            if 'keywords' in metadata:
                print(f"    关键词: {metadata['keywords']}")
            if 'summary' in metadata:
                print(f"    概括: {metadata['summary'][:50]}...")
    else:
        print("  未找到结果")

print("\n" + "=" * 80)
print("统一多语言数据库创建完成！")
print("=" * 80)
print("\n优势:")
print("✅ 使用BAAI/bge-m3多语言模型，统一向量空间")
print("✅ 支持中英文混合查询")
print("✅ 统一的元数据结构")
print("✅ 语言标识（language）和来源类型（source_type）")
print("✅ 完整的页码、关键词、概括信息")
print("✅ FAISS索引加速")
print(f"✅ 总计 {stats['total_documents']} 个文档（{chinese_success}个中文 + {english_success}个英文）")
