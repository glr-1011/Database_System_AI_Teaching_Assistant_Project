import os
import pandas as pd

chroma_db_path = "./chroma_db"

# 检查parquet文件
parquet_files = [f for f in os.listdir(chroma_db_path) if f.endswith('.parquet')]

print("ChromaDB Parquet文件:")
print("=" * 60)

for pf in parquet_files:
    filepath = os.path.join(chroma_db_path, pf)
    print(f"\n文件: {pf}")
    print("-" * 40)

    try:
        df = pd.read_parquet(filepath)

        print(f"  行数: {len(df)}")
        print(f"  列: {list(df.columns)}")

        # 显示前几行
        if len(df) > 0:
            print("\n  前3行数据:")
            for idx, row in df.head(3).iterrows():
                print(f"    行 {idx}:")
                for col in df.columns:
                    value = row[col]
                    if isinstance(value, str) and len(value) > 100:
                        value = value[:100] + "..."
                    elif isinstance(value, (bytes, bytearray)) and len(value) > 50:
                        value = str(value[:50]) + "..."
                    print(f"      {col}: {value}")
                print()
    except Exception as e:
        print(f"  读取失败: {e}")
        import traceback
        traceback.print_exc()
