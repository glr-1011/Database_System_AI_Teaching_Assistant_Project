import os
import pickle

index_path = "./chroma_db/index"

print("检查ChromaDB Index目录中的pkl文件:")
print("=" * 60)

pkl_files = [f for f in os.listdir(index_path) if f.endswith('.pkl')]

for pkl_file in pkl_files:
    filepath = os.path.join(index_path, pkl_file)
    print(f"\n文件: {pkl_file}")
    print("-" * 40)

    try:
        with open(filepath, 'rb') as f:
            data = pickle.load(f)

        print(f"  数据类型: {type(data)}")

        if isinstance(data, dict):
            print(f"  字典键数: {len(data)}")
            print(f"  键: {list(data.keys())[:10]}...")  # 只显示前10个键
            if len(data) > 0:
                first_key = list(data.keys())[0]
                first_value = data[first_key]
                print(f"  示例键: {first_key}")
                print(f"  示例值类型: {type(first_value)}")
                if isinstance(first_value, str):
                    print(f"  示例值: {first_value[:100]}...")
        elif isinstance(data, list):
            print(f"  列表长度: {len(data)}")
            if len(data) > 0:
                print(f"  第一个元素类型: {type(data[0])}")
                print(f"  第一个元素: {data[0]}")
        else:
            print(f"  数据内容: {str(data)[:200]}...")

    except Exception as e:
        print(f"  读取失败: {e}")

# 也检查bin文件大小
print("\n\n检查bin文件:")
print("=" * 60)
bin_files = [f for f in os.listdir(index_path) if f.endswith('.bin')]
for bin_file in bin_files:
    filepath = os.path.join(index_path, bin_file)
    size = os.path.getsize(filepath)
    print(f"  {bin_file}: {size / 1024:.2f} KB")
