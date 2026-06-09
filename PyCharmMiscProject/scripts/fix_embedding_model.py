#!/usr/bin/env python3
"""
修复嵌入模型加载问题

本脚本提供以下功能：
1. 配置HuggingFace镜像源
2. 下载并缓存BGE-M3模型
3. 验证模型是否可用
4. 提供本地模型加载方案
"""

import os
import sys

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

def setup_hf_mirror():
    """配置HuggingFace镜像源"""
    mirror_url = "https://hf-mirror.com"
    
    os.environ["HF_ENDPOINT"] = mirror_url
    os.environ["HF_HUB_URL"] = mirror_url
    os.environ["HF_HUB_ENDPOINT"] = mirror_url
    
    print(f"✅ HuggingFace镜像已配置: {mirror_url}")
    return True

def download_model():
    """下载BGE-M3模型"""
    print("\n" + "=" * 60)
    print("开始下载BAAI/bge-m3模型")
    print("=" * 60)
    
    try:
        from sentence_transformers import SentenceTransformer
        
        cache_dir = os.path.join(project_root, "model_cache")
        os.makedirs(cache_dir, exist_ok=True)
        
        print(f"缓存目录: {cache_dir}")
        print("正在从镜像源下载模型，这可能需要几分钟...")
        
        model = SentenceTransformer(
            "BAAI/bge-m3",
            cache_folder=cache_dir,
            trust_remote_code=True
        )
        
        print("\n✅ 模型下载成功！")
        print(f"模型名称: {model.model_card_data.get('model_name', 'BAAI/bge-m3')}")
        print(f"模型维度: {model.get_sentence_embedding_dimension()}")
        print(f"缓存路径: {cache_dir}")
        
        return model
    except Exception as e:
        print(f"\n❌ 模型下载失败: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_model(model):
    """测试模型是否可用"""
    print("\n" + "=" * 60)
    print("测试模型")
    print("=" * 60)
    
    try:
        test_texts = [
            "数据库是什么？",
            "What is a database?",
            "SQL的基本语法",
            "事务的ACID特性"
        ]
        
        print("测试文本:")
        for text in test_texts:
            print(f"  - {text}")
        
        embeddings = model.encode(test_texts, normalize_embeddings=True)
        
        print(f"\n✅ 模型测试成功！")
        print(f"嵌入维度: {embeddings.shape[1]}")
        print(f"嵌入数量: {embeddings.shape[0]}")
        
        return True
    except Exception as e:
        print(f"\n❌ 模型测试失败: {e}")
        return False

def check_local_models():
    """检查本地模型"""
    print("\n" + "=" * 60)
    print("检查本地模型")
    print("=" * 60)
    
    cache_dir = os.path.join(project_root, "model_cache")
    model_paths = []
    
    if os.path.exists(cache_dir):
        for root, dirs, files in os.walk(cache_dir):
            for file in files:
                if "config.json" in file:
                    model_path = os.path.dirname(root)
                    if model_path not in model_paths:
                        model_paths.append(model_path)
    
    if model_paths:
        print(f"找到 {len(model_paths)} 个本地模型:")
        for i, path in enumerate(model_paths, 1):
            print(f"  {i}. {path}")
        return model_paths
    else:
        print("未找到本地模型")
        return []

def load_local_model():
    """尝试加载本地模型"""
    print("\n" + "=" * 60)
    print("尝试加载本地模型")
    print("=" * 60)
    
    local_models = check_local_models()
    
    if not local_models:
        print("没有本地模型，需要下载")
        return None
    
    try:
        from sentence_transformers import SentenceTransformer
        
        for model_path in local_models:
            try:
                print(f"尝试加载: {model_path}")
                model = SentenceTransformer(model_path)
                
                if test_model(model):
                    print(f"\n✅ 成功加载本地模型: {model_path}")
                    return model
            except Exception as e:
                print(f"  ❌ 加载失败: {e}")
                continue
        
        return None
    except ImportError:
        print("❌ sentence_transformers未安装")
        return None

def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("BGE-M3嵌入模型修复工具")
    print("=" * 60)
    
    # 1. 配置镜像
    setup_hf_mirror()
    
    # 2. 尝试加载本地模型
    model = load_local_model()
    
    if model is None:
        # 3. 下载模型
        model = download_model()
        
        if model:
            # 4. 测试模型
            test_model(model)
    
    print("\n" + "=" * 60)
    if model:
        print("✅ 模型准备完成！")
        print("现在可以重启API服务器使用新的嵌入模型")
    else:
        print("❌ 模型准备失败")
        print("请检查网络连接或手动下载模型")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
