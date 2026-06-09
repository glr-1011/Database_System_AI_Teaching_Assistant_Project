# 实体类API接口文档

## 📋 概述

数据库课程AI助教API现在支持实体类接口，前端可以直接传递学生和问题实体对象。

## 🎯 新增的实体类

### 1. StudentEntity（学生实体）

```python
{
    "id": 1,                          # 学生数据库ID（可选）
    "student_id": "2024001",            # 学号（必填）
    "name": "张三",                     # 姓名（必填）
    "email": "zhangsan@example.com",    # 邮箱（可选）
    "class_name": "计算机1班",          # 班级（可选）
    "skill_level": "intermediate",        # 技能水平（可选，默认：beginner）
    "current_chapter": 3,               # 当前学习章节（可选，默认：1）
    "total_experiments_completed": 5,      # 完成实验总数（可选，默认：0）
    "created_at": "2024-01-29T10:00:00",  # 创建时间（可选）
    "updated_at": "2024-01-29T10:00:00"   # 更新时间（可选）
}
```

### 2. QuestionEntity（问题实体）

```python
{
    "id": 1,                          # 问题数据库ID（可选）
    "student_id": "2024001",            # 学号（必填）
    "content": "什么是数据库的三范式？",    # 问题内容（必填）
    "answer": "第三范式是...",           # AI回答（可选）
    "session_id": "session_001",         # 会话ID（可选）
    "chapter": 3,                       # 相关章节（可选）
    "is_resolved": true,                 # 是否已解决（可选，默认：false）
    "created_at": "2024-01-29T10:00:00",  # 提问时间（可选）
    "answered_at": "2024-01-29T10:01:00" # 回答时间（可选）
}
```

## 🚀 新增的API接口

### 1. 使用实体类提问 ⭐

**POST** `/api/question/with-entity`

使用实体类提交问题并获取AI回答。

**请求体：**
```json
{
  "student": {
    "student_id": "2024001",
    "name": "张三",
    "email": "zhangsan@example.com",
    "class_name": "计算机1班",
    "skill_level": "intermediate",
    "current_chapter": 3,
    "total_experiments_completed": 5
  },
  "question": {
    "student_id": "2024001",
    "content": "什么是数据库的三范式？",
    "session_id": "entity_test_session"
  },
  "session_id": "entity_test_session",
  "use_knowledge_base": true
}
```

**响应示例：**
```json
{
  "question": {
    "id": 1,
    "student_id": "2024001",
    "content": "什么是数据库的三范式？",
    "answer": "数据库的三范式（Three Normal Forms）...",
    "session_id": "entity_test_session",
    "is_resolved": true,
    "created_at": "2024-01-29T19:40:53.681249",
    "answered_at": "2024-01-29T19:40:53.681249"
  },
  "student": {
    "student_id": "2024001",
    "name": "张三",
    "email": "zhangsan@example.com",
    "class_name": "计算机1班",
    "skill_level": "intermediate",
    "current_chapter": 3,
    "total_experiments_completed": 5
  },
  "sources": [],
  "quality_metrics": {
    "answer_length": 1279,
    "avg_relevance": 0,
    "keyword_coverage": 0
  },
  "timestamp": "2024-01-29T19:40:53.681249"
}
```

### 2. 创建学生

**POST** `/api/students`

创建或更新学生信息。

**请求体：**
```json
{
  "student_id": "2024002",
  "name": "李四",
  "email": "lisi@example.com",
  "class_name": "计算机2班",
  "skill_level": "beginner",
  "current_chapter": 1,
  "total_experiments_completed": 0
}
```

**响应示例：**
```json
{
  "student_id": "2024002",
  "name": "李四",
  "email": "lisi@example.com",
  "class_name": "计算机2班",
  "skill_level": "beginner",
  "current_chapter": 1,
  "total_experiments_completed": 0
}
```

### 3. 获取学生信息

**GET** `/api/students/{student_id}`

根据学号获取学生信息。

**响应示例：**
```json
{
  "id": 1,
  "student_id": "2024001",
  "name": "张三",
  "email": "zhangsan@example.com",
  "class_name": "计算机1班",
  "skill_level": "intermediate",
  "current_chapter": 3,
  "total_experiments_completed": 5,
  "created_at": "2024-01-29T10:00:00",
  "updated_at": "2024-01-29T10:00:00"
}
```

### 4. 获取学生列表

**GET** `/api/students`

获取学生列表，支持分页和筛选。

**查询参数：**
- `page`: 页码（默认：1）
- `page_size`: 每页数量（默认：10）
- `class_name`: 班级筛选（可选）

**示例：**
```
GET /api/students?page=1&page_size=10
GET /api/students?page=1&page_size=10&class_name=计算机1班
```

**响应示例：**
```json
{
  "students": [
    {
      "student_id": "2024001",
      "name": "张三",
      "class_name": "计算机1班"
    },
    {
      "student_id": "2024002",
      "name": "李四",
      "class_name": "计算机2班"
    }
  ],
  "total": 2,
  "page": 1,
  "page_size": 10
}
```

### 5. 获取学生的问题列表

**GET** `/api/questions/{student_id}`

获取指定学生的问题列表，支持分页。

**查询参数：**
- `page`: 页码（默认：1）
- `page_size`: 每页数量（默认：10）

**示例：**
```
GET /api/questions/2024001?page=1&page_size=10
```

**响应示例：**
```json
{
  "questions": [
    {
      "id": 1,
      "student_id": "2024001",
      "content": "什么是数据库的三范式？",
      "answer": "第三范式是...",
      "created_at": "2024-01-29T19:40:53.681249"
    }
  ],
  "total": 1,
  "page": 1,
  "page_size": 10
}
```

## 💡 使用示例

### Python示例

```python
import requests

# 使用实体类提问
student_data = {
    "student_id": "2024001",
    "name": "张三",
    "email": "zhangsan@example.com",
    "class_name": "计算机1班",
    "skill_level": "intermediate",
    "current_chapter": 3,
    "total_experiments_completed": 5
}

question_data = {
    "student_id": "2024001",
    "content": "什么是数据库的三范式？",
    "session_id": "my_session"
}

payload = {
    "student": student_data,
    "question": question_data,
    "session_id": "my_session",
    "use_knowledge_base": True
}

response = requests.post(
    "http://localhost:8000/api/question/with-entity",
    json=payload
)

result = response.json()
print(f"回答: {result['question']['answer']}")
```

### JavaScript示例

```javascript
// 使用实体类提问
const studentData = {
    student_id: "2024001",
    name: "张三",
    email: "zhangsan@example.com",
    class_name: "计算机1班",
    skill_level: "intermediate",
    current_chapter: 3,
    total_experiments_completed: 5
};

const questionData = {
    student_id: "2024001",
    content: "什么是数据库的三范式？",
    session_id: "my_session"
};

const payload = {
    student: studentData,
    question: questionData,
    session_id: "my_session",
    use_knowledge_base: true
};

fetch('http://localhost:8000/api/question/with-entity', {
    method: 'POST',
    headers: {
        'Content-Type': 'application/json'
    },
    body: JSON.stringify(payload)
})
.then(response => response.json())
.then(result => {
    console.log('回答:', result.question.answer);
});
```

## 📊 数据库集成

### 自动保存到数据库

当使用实体类接口时，系统会自动：
1. 保存学生信息到 `students` 表
2. 保存问题信息到 `question_logs` 表
3. 更新学生的学习进度

### 数据库表结构

**students 表：**
- `id`: 主键ID
- `student_id`: 学号（唯一）
- `name`: 姓名
- `email`: 邮箱
- `class_name`: 班级
- `skill_level`: 技能水平
- `current_chapter`: 当前学习章节
- `total_experiments_completed`: 完成实验总数
- `created_at`: 创建时间
- `updated_at`: 更新时间

**question_logs 表：**
- `id`: 主键ID
- `student_id`: 学号
- `question`: 问题内容
- `answer`: AI回答
- `session_id`: 会话ID
- `created_at`: 创建时间

## ⚠️ 注意事项

1. **MySQL连接**：部分接口需要MySQL数据库支持
   - 如果MySQL未启用，将返回503错误
   - 提问接口可以正常工作，但不会保存数据

2. **学生ID唯一性**：`student_id` 是唯一标识符
   - 如果学生已存在，会更新学生信息
   - 如果学生不存在，会创建新学生

3. **时间格式**：所有时间字段使用ISO 8601格式
   - 例如：`2024-01-29T10:00:00.000000`

4. **分页参数**：
   - `page` 从1开始
   - `page_size` 建议不超过100

## 🧪 测试

运行测试脚本：

```bash
python PyCharmMiscProject/api/test_entity_api.py
```

测试脚本会测试以下功能：
1. 使用实体类提问
2. 创建学生
3. 获取学生信息
4. 获取学生列表
5. 获取学生的问题列表

## 📚 完整API文档

查看完整API文档：
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

---

**更新时间**: 2024-01-29
**版本**: 1.1.0
