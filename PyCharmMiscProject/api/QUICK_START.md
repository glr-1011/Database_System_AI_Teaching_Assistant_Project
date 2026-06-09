# 数据库课程AI助教API - 快速开始

## 🎉 API已成功启动！

服务地址：http://localhost:8000

## 📋 测试结果

✅ 根路径测试 - 成功
✅ 智能问答测试 - 成功
✅ 对话历史测试 - 成功
✅ 统计信息测试 - 成功

## 🚀 快速使用

### 1. 使用Python调用API

```python
import requests

# 提问
response = requests.post(
    "http://localhost:8000/api/question",
    json={
        "question": "什么是数据库的三范式？",
        "student_id": "2024001",
        "session_id": "my_session"
    }
)

result = response.json()
print(f"问题: {result['question']}")
print(f"回答: {result['answer']}")
```

### 2. 使用curl调用API

```bash
# 提问
curl -X POST http://localhost:8000/api/question \
  -H "Content-Type: application/json" \
  -d '{
    "question": "什么是ACID特性？",
    "student_id": "2024001",
    "session_id": "my_session"
  }'
```

## 📚 API接口文档

### 1. 根路径
**GET** `/`

返回API基本信息。

### 2. 健康检查
**GET** `/api/health`

检查服务健康状态。

### 3. 智能问答
**POST** `/api/question`

提交问题并获取AI回答。

**请求参数：**
```json
{
  "question": "学生问题",
  "student_id": "学生ID（可选）",
  "session_id": "会话ID（可选）",
  "use_knowledge_base": true
}
```

**响应示例：**
```json
{
  "question": "什么是数据库的三范式？",
  "answer": "数据库的三范式（Three Normal Forms）...",
  "sources": [],
  "quality_metrics": {
    "answer_length": 1234,
    "avg_relevance": 0.8,
    "keyword_coverage": 0.8
  },
  "timestamp": "2026-01-29T19:40:53.681249",
  "student_id": "2024001",
  "session_id": "test_session"
}
```

### 4. 对话历史
**GET** `/api/history/{session_id}`

获取指定会话的对话历史。

### 5. 统计信息
**GET** `/api/stats`

获取系统统计信息。

## 🔧 配置说明

### 环境变量配置

在 `PyCharmMiscProject/RAG/.env` 文件中配置：

```env
# 腾讯云API配置
TENCENT_SECRET_ID=your_secret_id_id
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

## 🎯 功能特性

- ✅ **智能问答**：基于腾讯混元AI的智能问答系统
- ✅ **知识库集成**：内置数据库课程知识库
- ✅ **MySQL集成**：支持将问答记录保存到MySQL数据库
- ✅ **对话历史**：支持多轮对话和会话管理
- ✅ **统计分析**：提供问答统计和数据分析
- ✅ **RESTful API**：完整的REST API接口
- ✅ **CORS支持**：支持跨域请求

## 📝 测试脚本

运行测试脚本：

```bash
python PyCharmMiscProject/api/simple_test.py
```

## 🌐 访问API文档

启动服务后，访问以下地址查看API文档：

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## 📖 更多文档

详细文档请查看：[api/README.md](file:///c:/Users/churi/OneDrive/Desktop/北京交通大学/大创/PyCharmMiscProject/api/README.md)

## ⚠️ 注意事项

1. **MySQL连接**：当前MySQL连接失败，API可以正常运行但不会保存数据到数据库
   - 错误：Access denied for user 'root'@'localhost'
   - 解决：检查 `.env` 文件中的MySQL密码配置

2. **腾讯云API**：确保已正确配置腾讯云API密钥
   - Secret ID 和 Secret Key 已配置
   - 模型：hunyuan-pro

3. **服务端口**：默认使用8000端口
   - 如需修改，请编辑 `api/app.py` 中的启动配置

## 🎓 示例问题

可以尝试以下问题：

- "什么是数据库的三范式？"
- "什么是ACID特性？"
- "如何优化SQL查询性能？"
- "什么是数据库索引？"
- "什么是事务？"
- "什么是死锁？"

## 📞 技术支持

如有问题，请检查：
1. 环境变量配置是否正确
2. 网络连接是否正常
3. 依赖包是否已安装

---

**祝使用愉快！** 🎊
