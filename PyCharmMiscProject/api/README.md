# 数据库课程AI助教API

基于腾讯混元AI和MySQL的数据库课程智能问答系统后端服务。

## 功能特性

- ✅ 智能问答：基于腾讯混元AI的智能问答系统
- ✅ 知识库集成：内置数据库课程知识库，支持知识检索
- ✅ MySQL集成：支持将问答记录保存到MySQL数据库
- ✅ 对话历史：支持多轮对话和会话管理
- ✅ 统计分析：提供问答统计和数据分析
- ✅ RESTful API：完整的REST API接口
- ✅ CORS支持：支持跨域请求

## 技术栈

- **FastAPI**: 高性能Web框架
- **腾讯混元AI**: 大语言模型
- **MySQL**: 关系型数据库
- **Pydantic**: 数据验证和序列化
- **python-dotenv**: 环境变量管理

## 安装依赖

```bash
pip install fastapi uvicorn requests
pip install python-dotenv
pip install mysql-connector-python
pip install tencentcloud-sdk-python
```

## 配置

在项目根目录的 `.env` 文件中配置以下环境变量：

```env
# 腾讯云API配置
TENCENT_SECRET_ID=your_secret_id
TENCENT_SECRET_KEY=your_secret_key
TENCENT_REGION=ap-beijing
TENCENT_HUNYUAN_MODEL=hunyuan-pro

# MySQL数据库配置
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_DATABASE=database_tutor
MYSQL_USER=root
MYSQL_PASSWORD=your_password
MYSQL_CHARSET=utf8mb4
```

## 启动服务

### 方式1：直接运行

```bash
cd PyCharmMiscProject
python api/app.py
```

### 方式2：使用uvicorn

```bash
cd PyCharmMiscProject
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

服务启动后，访问：http://localhost:8000

## API接口文档

启动服务后，访问以下地址查看API文档：

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## API接口

### 1. 根路径

**GET** `/`

返回API基本信息。

**响应示例：**
```json
{
  "message": "数据库课程AI助教API",
  "version": "1.0.0",
  "endpoints": {
    "POST /api/question": "提问",
    "GET /api/health": "健康检查",
    "GET /api/stats": "统计信息",
    "GET /api/history/{session_id}": "对话历史"
  }
}
```

### 2. 健康检查

**GET** `/api/health`

检查服务健康状态。

**响应示例：**
```json
{
  "status": "healthy",
  "mysql_connected": true,
  "hunyuan_connected": true,
  "timestamp": "2024-01-29T10:00:00"
}
```

### 3. 智能问答

**POST** `/api/question`

提交问题并获取AI回答。

**请求参数：**
```json
{
  "question": "什么是数据库的三范式？",
  "student_id": "2024001",
  "session_id": "session_001",
  "use_knowledge_base": true
}
```

**响应示例：**
```json
{
  "question": "什么是数据库的三范式？",
  "answer": "第三范式（3NF）是数据库规范化的一种形式...",
  "sources": [
    {
      "source": "database_concepts",
      "category": "database_concepts",
      "relevance_score": 0.8
    }
  ],
  "quality_metrics": {
    "answer_length": 256,
    "avg_relevance": 0.8,
    "keyword_coverage": 0.8
  },
  "timestamp": "2024-01-29T10:00:00",
  "student_id": "2024001",
  "session_id": "session_001"
}
```

### 4. 对话历史

**GET** `/api/history/{session_id}`

获取指定会话的对话历史。

**响应示例：**
```json
[
  {
    "question": "什么是数据库的三范式？",
    "answer": "第三范式（3NF）是数据库规范化的一种形式...",
    "timestamp": "2024-01-29T10:00:00"
  }
]
```

### 5. 统计信息

**GET** `/api/stats`

获取系统统计信息。

**响应示例：**
```json
{
  "total_questions": 100,
  "total_students": 50,
  "total_experiments": 200,
  "timestamp": "2024-01-29T10:00:00"
}
```

## 测试API

### 使用测试脚本

```bash
cd PyCharmMiscProject
python api/test_api.py
```

### 使用curl

```bash
# 健康检查
curl http://localhost:8000/api/health

# 提问
curl -X POST http://localhost:8000/api/question \
  -H "Content-Type: application/json" \
  -d '{
    "question": "什么是数据库的三范式？",
    "student_id": "2024001",
    "session_id": "test_session"
  }'

# 获取对话历史
curl http://localhost:8000/api/history/test_session

# 获取统计信息
curl http://localhost:8000/api/stats
```

### 使用Python requests

```python
import requests

# 提问
response = requests.post(
    "http://localhost:8000/api/question",
    json={
        "question": "什么是数据库的三范式？",
        "student_id": "2024001",
        "session_id": "test_session"
    }
)

result = response.json()
print(result['answer'])
```

## 项目结构

```
PyCharmMiscProject/
├── api/
│   ├── __init__.py          # API模块初始化
│   ├── app.py               # FastAPI应用主文件
│   ├── models.py            # 数据模型定义
│   ├── test_api.py          # API测试脚本
│   └── README.md            # API文档
├── config/
│   └── database_config.py   # 数据库配置
├── core/
│   ├── knowledge_base.py    # 知识库管理
│   ├── mysql_manager.py     # MySQL管理器
│   └── ...
└── .env                     # 环境变量配置
```

## 知识库

当前内置的知识库包含以下内容：

- 数据库概念（3NF、ACID、索引、事务等）
- SQL示例（SELECT、INSERT、UPDATE、DELETE、JOIN等）

## 扩展功能

### 添加更多知识

在 `api/app.py` 中的 `_load_knowledge_base` 方法中添加更多知识：

```python
self.knowledge_base = {
    'database_concepts': {
        'NEW_CONCEPT': '概念描述...',
    },
    'sql_examples': {
        'new_example': 'SQL语句示例...',
    }
}
```

### 集成ChromaDB

可以集成ChromaDB向量数据库，实现更强大的知识检索功能。

### 添加用户认证

可以添加JWT认证或OAuth认证，保护API接口。

## 注意事项

1. 确保MySQL数据库已创建并初始化
2. 确保腾讯云API密钥配置正确
3. 建议在生产环境使用HTTPS
4. 建议添加API限流和日志记录

## 故障排除

### MySQL连接失败

检查 `.env` 文件中的MySQL配置是否正确。

### 腾讯云API调用失败

检查 `.env` 文件中的 `TENCENT_SECRET_ID` 和 `TENCENT_SECRET_KEY` 是否正确。

### 端口被占用

修改启动命令中的端口号，或关闭占用8000端口的程序。

## 许可证

MIT License
