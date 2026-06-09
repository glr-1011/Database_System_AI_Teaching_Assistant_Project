import sqlite3
import os

sqlite_path = "./chroma_db/chroma.sqlite3"

if not os.path.exists(sqlite_path):
    print(f"SQLite文件不存在: {sqlite_path}")
    exit(1)

conn = sqlite3.connect(sqlite_path)
cursor = conn.cursor()

# 获取所有表
cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
tables = cursor.fetchall()

print("ChromaDB 表结构:")
print("=" * 60)

for table in tables:
    table_name = table[0]
    print(f"\n表: {table_name}")
    print("-" * 40)
    
    try:
        cursor.execute(f"PRAGMA table_info({table_name})")
        columns = cursor.fetchall()
        for col in columns:
            print(f"  {col[1]} ({col[2]})")
    except Exception as e:
        print(f"  获取列信息失败: {e}")

# 查看embeddings表的数据样本
print("\n\nembeddings表数据样本:")
print("=" * 60)
try:
    cursor.execute("SELECT * FROM embeddings LIMIT 1")
    row = cursor.fetchone()
    if row:
        cursor.execute("PRAGMA table_info(embeddings)")
        columns = cursor.fetchall()
        for i, col in enumerate(columns):
            col_name = col[1]
            value = row[i] if i < len(row) else None
            if value and isinstance(value, str) and len(value) > 100:
                value = value[:100] + "..."
            print(f"  {col_name}: {value}")
    else:
        print("  无数据")
except Exception as e:
    print(f"  查询失败: {e}")

# 查看embedding_metadata表的数据样本
print("\n\nembedding_metadata表数据样本:")
print("=" * 60)
try:
    cursor.execute("SELECT * FROM embedding_metadata LIMIT 1")
    row = cursor.fetchone()
    if row:
        cursor.execute("PRAGMA table_info(embedding_metadata)")
        columns = cursor.fetchall()
        for i, col in enumerate(columns):
            col_name = col[1]
            value = row[i] if i < len(row) else None
            if value and isinstance(value, str) and len(value) > 100:
                value = value[:100] + "..."
            print(f"  {col_name}: {value}")
    else:
        print("  无数据")
except Exception as e:
    print(f"  查询失败: {e}")

# 统计文档数量
print("\n\n文档统计:")
print("=" * 60)
try:
    cursor.execute("SELECT COUNT(*) FROM embeddings")
    count = cursor.fetchone()[0]
    print(f"  embeddings表记录数: {count}")
except Exception as e:
    print(f"  统计失败: {e}")

conn.close()
