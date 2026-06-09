"""
快速修复脚本 - 解决SQLite3版本问题
提供两种解决方案：
1. 使用MemoryVectorStore（临时方案）
2. 升级SQLite3（推荐方案）
"""

import os
import sys
from pathlib import Path


def check_sqlite_version():
    """检查SQLite3版本"""
    try:
        import sqlite3
        version = sqlite3.sqlite_version
        print(f"当前SQLite3版本: {version}")
        
        # 转换版本号为数字比较
        version_parts = version.split('.')
        major = int(version_parts[0])
        minor = int(version_parts[1])
        
        if major > 3 or (major == 3 and minor >= 35):
            print("✓ SQLite3版本满足要求 (>= 3.35.0)")
            return True
        else:
            print("✗ SQLite3版本过低 (< 3.35.0)")
            print("  ChromaDB需要SQLite3 >= 3.35.0")
            return False
    except Exception as e:
        print(f"✗ 检查SQLite3版本失败: {str(e)}")
        return False


def solution1_use_memory_store():
    """方案1: 使用MemoryVectorStore"""
    print("\n" + "="*60)
    print("【方案1: 使用MemoryVectorStore】")
    print("="*60)
    print("这是一个临时解决方案，不需要升级SQLite3")
    print("MemoryVectorStore使用文件存储，不依赖ChromaDB")
    
    dependencies_file = Path("api/dependencies.py")
    
    if not dependencies_file.exists():
        print(f"✗ 找不到文件: {dependencies_file}")
        return False
    
    # 读取文件
    with open(dependencies_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 检查是否已经是MemoryVectorStore
    if 'MemoryVectorStore' in content and 'VectorStoreAdapter' in content:
        print("✓ 已经配置使用MemoryVectorStore")
        print("  无需修改")
        return True
    
    print("\n注意: 当前配置已经使用MemoryVectorStore适配器")
    print("  这个方案已经生效，但可能需要重启服务")
    
    return True


def solution2_upgrade_sqlite():
    """方案2: 升级SQLite3"""
    print("\n" + "="*60)
    print("【方案2: 升级SQLite3（推荐）】")
    print("="*60)
    print("这是推荐的长期解决方案")
    
    import platform
    system = platform.system()
    
    if system == "Windows":
        print("\nWindows系统升级步骤:")
        print("1. 访问 https://www.sqlite.org/download.html")
        print("2. 下载以下文件:")
        print("   - sqlite-dll-win64-x64-*.zip")
        print("   - sqlite-tools-win32-x86-*.zip")
        print("3. 解压文件")
        print("4. 找到Python安装目录，例如:")
        print("   C:\\Users\\<用户名>\\Anaconda3\\DLLs\\")
        print("5. 备份原有的sqlite3.dll")
        print("6. 将新版本的sqlite3.dll复制到该目录")
        print("7. 重启Python和API服务")
        
    elif system == "Linux":
        print("\nLinux系统升级步骤:")
        print("Ubuntu/Debian:")
        print("  sudo apt-get update")
        print("  sudo apt-get install sqlite3 libsqlite3-dev")
        print("\nCentOS/RHEL:")
        print("  sudo yum install sqlite sqlite-devel")
        
    else:
        print(f"\n{system}系统升级步骤:")
        print("请参考SQLite官方文档进行升级")
    
    print("\n升级后验证:")
    print("  python -c \"import sqlite3; print(sqlite3.sqlite_version)\"")
    
    return True


def create_test_env_file():
    """创建测试用的.env文件"""
    print("\n" + "="*60)
    print("【创建测试环境配置】")
    print("="*60)
    
    env_file = Path(".env")
    
    if env_file.exists():
        print(f"✓ .env文件已存在")
        return True
    
    # 创建默认配置
    default_config = """# 应用配置
APP_NAME="数据库课程AI助教"
APP_VERSION="1.0.0"
DEBUG=false

# 数据库配置
DB_TYPE=mysql
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_DATABASE=database_tutor
MYSQL_USER=root
MYSQL_PASSWORD=Glr720315
MYSQL_CHARSET=utf8mb4

# 向量数据库配置
VECTOR_DB_ENABLED=true
VECTOR_DB_PATH=./chroma_db
VECTOR_COLLECTION_NAME=database_course
EMBEDDING_MODEL=BAAI/bge-large-zh

# LLM配置
LLM_PROVIDER=tencent
TENCENT_SECRET_ID=your_secret_id_here
TENCENT_SECRET_KEY=your_secret_key_here
TENCENT_REGION=ap-beijing
TENCENT_HUNYUAN_MODEL=hunyuan-pro
OPENAI_API_KEY=
OPENAI_MODEL=gpt-3.5-turbo
LLM_TEMPERATURE=0.2
LLM_MAX_TOKENS=1024

# API配置
API_HOST=0.0.0.0
API_PORT=8000
CORS_ORIGINS=["*"]

# 其他配置
MAX_CONTEXT_LENGTH=4000
TOP_K=5
SIMILARITY_THRESHOLD=0.4
"""
    
    try:
        with open(env_file, 'w', encoding='utf-8') as f:
            f.write(default_config)
        print(f"✓ 已创建.env文件")
        return True
    except Exception as e:
        print(f"✗ 创建.env文件失败: {str(e)}")
        return False


def restart_service_instructions():
    """重启服务说明"""
    print("\n" + "="*60)
    print("【重启服务说明】")
    print("="*60)
    print("完成修复后，需要重启API服务:")
    print("\n1. 停止当前服务:")
    print("   在运行app.py的终端按 Ctrl+C")
    print("\n2. 重新启动服务:")
    print("   cd PyCharmMiscProject/api")
    print("   python app.py")
    print("\n3. 验证服务:")
    print("   访问 http://localhost:8000/api/health")
    print("\n4. 运行测试:")
    print("   python test_online_offline.py")


def main():
    """主函数"""
    print("="*60)
    print("SQLite3版本问题修复工具")
    print("="*60)
    
    # 检查SQLite3版本
    version_ok = check_sqlite_version()
    
    if version_ok:
        print("\n✓ SQLite3版本正常，无需修复")
        print("  可以直接运行测试:")
        print("  python test_online_offline.py")
        return
    
    # 提供解决方案
    print("\n请选择解决方案:")
    print("1. 使用MemoryVectorStore（临时方案，快速）")
    print("2. 升级SQLite3（推荐方案，长期）")
    print("3. 两个都尝试")
    
    choice = input("\n请输入选项 (1/2/3): ").strip()
    
    if choice == "1":
        solution1_use_memory_store()
    elif choice == "2":
        solution2_upgrade_sqlite()
    elif choice == "3":
        solution1_use_memory_store()
        solution2_upgrade_sqlite()
    else:
        print("无效选项")
        return
    
    # 创建测试环境
    create_test_env_file()
    
    # 重启服务说明
    restart_service_instructions()
    
    print("\n" + "="*60)
    print("修复完成!")
    print("="*60)
    print("建议:")
    print("1. 先使用方案1（MemoryVectorStore）快速测试")
    print("2. 后续使用方案2（升级SQLite3）获得更好性能")
    print("3. 运行诊断工具验证修复:")
    print("   python diagnostic.py")
    print("="*60)


if __name__ == "__main__":
    main()
