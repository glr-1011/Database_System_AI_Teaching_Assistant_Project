"""启动服务器脚本"""
import os
import sys
import io

# 设置标准输出为UTF-8编码（修复终端乱码问题）
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# 设置项目路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# 设置模型缓存路径
os.environ['SENTENCE_TRANSFORMERS_HOME'] = os.path.join(project_root, '..', 'model_cache')

# 设置环境变量确保中文输出正确
os.environ['PYTHONIOENCODING'] = 'utf-8'
os.environ['LC_ALL'] = 'zh_CN.UTF-8'
os.environ['LANG'] = 'zh_CN.UTF-8'

from uvicorn import run

if __name__ == "__main__":
    run("api.app:app", host="0.0.0.0", port=8000, log_level="debug")
