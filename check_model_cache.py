import os
from pathlib import Path

print("=" * 60)
print("检查本地BGE模型缓存")
print("=" * 60)

# 检查HuggingFace缓存目录
hf_cache = Path.home() / '.cache' / 'huggingface'
print(f"\nHuggingFace缓存目录: {hf_cache}")
print(f"存在: {hf_cache.exists()}")

if hf_cache.exists():
    print("\nBGE模型缓存:")
    bge_models = []
    for item in hf_cache.rglob('*'):
        if 'bge' in str(item).lower():
            if item.is_dir():
                rel_path = item.relative_to(hf_cache)
                print(f"  - {rel_path}")
                bge_models.append(item)
    
    print(f"\n找到 {len(bge_models)} 个BGE相关目录")
    
    # 检查具体的模型文件
    print("\n检查BAAI/bge-m3:")
    bge_m3_path = hf_cache / 'hub' / 'models--BAAI--bge-m3'
    if bge_m3_path.exists():
        print(f"  ✓ 存在: {bge_m3_path}")
        # 检查snapshots
        snapshots = list(bge_m3_path.glob('snapshots/*'))
        if snapshots:
            print(f"  快照数量: {len(snapshots)}")
            for snap in snapshots:
                print(f"    - {snap.name}")
                # 检查模型文件
                model_files = list(snap.glob('*'))
                print(f"      文件数量: {len(model_files)}")
                for f in model_files[:5]:
                    print(f"        {f.name}")
                if len(model_files) > 5:
                    print(f"        ... 还有 {len(model_files) - 5} 个文件")
    else:
        print(f"  ✗ 不存在")
    
    print("\n检查BAAI/bge-large-zh:")
    bge_large_zh_path = hf_cache / 'hub' / 'models--BAAI--bge-large-zh'
    if bge_large_zh_path.exists():
        print(f"  ✓ 存在: {bge_large_zh_path}")
        snapshots = list(bge_large_zh_path.glob('snapshots/*'))
        if snapshots:
            print(f"  快照数量: {len(snapshots)}")
    else:
        print(f"  ✗ 不存在")

# 检查sentence_transformers缓存
print("\n" + "=" * 60)
print("检查Sentence Transformers缓存")
print("=" * 60)

st_cache_root = Path.home() / '.cache' / 'torch' / 'sentence_transformers'
print(f"\nSentence Transformers缓存目录: {st_cache_root}")
print(f"存在: {st_cache_root.exists()}")

if st_cache_root.exists():
    print("\n缓存的模型:")
    for item in st_cache_root.iterdir():
        if item.is_dir():
            print(f"  - {item.name}")

# 检查环境变量
print("\n" + "=" * 60)
print("环境变量")
print("=" * 60)
print(f"HF_HOME: {os.environ.get('HF_HOME', '未设置')}")
print(f"HF_HUB_CACHE: {os.environ.get('HF_HUB_CACHE', '未设置')}")
print(f"TRANSFORMERS_CACHE: {os.environ.get('TRANSFORMERS_CACHE', '未设置')}")
print(f"SENTENCE_TRANSFORMERS_HOME: {os.environ.get('SENTENCE_TRANSFORMERS_HOME', '未设置')}")

print("\n" + "=" * 60)
