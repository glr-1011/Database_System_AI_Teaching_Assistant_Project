# 学生管理API接口文档

## 概述

本文档描述了数据库助教系统中的学生管理API接口。这些接口提供了完整的CRUD（创建、读取、更新、删除）功能，支持单个学生操作和批量操作。

## 基础信息

- **基础URL**: `http://localhost:8000`
- **数据格式**: JSON
- **字符编码**: UTF-8

## 接口列表

### 1. 创建单个学生

**接口地址**: `POST /api/students`

**请求示例**:
```json
{
  "student_id": "2024001",
  "name": "张三",
  "email": "zhangsan@example.com",
  "class_name": "计算机1班",
  "skill_level": "intermediate",
  "current_chapter": 3,
  "total_experiments_completed": 5
}
```

**响应示例**:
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
  "created_at": "2026-01-29T12:00:00",
  "updated_at": "2026-01-29T12:00:00"
}
```

**字段说明**:

| 字段名 | 类型 | 必填 | 说明 |
|--------|------|------|------|
| student_id | string | 是 | 学号（唯一） |
| name | string | 是 | 姓名 |
| email | string | 否 | 邮箱 |
| class_name | string | 否 | 班级 |
| skill_level | string | 否 | 技能水平（beginner/intermediate/advanced） |
| current_chapter | integer | 否 | 当前学习章节 |
| total_experiments_completed | integer | 否 | 完成实验总数 |

---

### 2. 批量创建学生

**接口地址**: `POST /api/students/batch`

**请求示例**:
```json
[
  {
    "student_id": "2024002",
    "name": "李四",
    "email": "lisi@example.com",
    "class_name": "计算机2班",
    "skill_level": "beginner",
    "current_chapter": 1,
    "total_experiments_completed": 0
  },
  {
    "student_id": "2024003",
    "name": "王五",
    "email": "wangwu@example.com",
    "class_name": "计算机2班",
    "skill_level": "intermediate",
    "current_chapter": 3,
    "total_experiments_completed": 5
  }
]
```

**响应示例**:
```json
{
  "message": "批量创建完成",
  "success_count": 2,
  "failed_count": 0,
  "failed_students": []
}
```

---

### 3. 获取单个学生信息

**接口地址**: `GET /api/students/{student_id}`

**请求示例**: `GET /api/students/2024001`

**响应示例**:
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
  "created_at": "2026-01-29T12:00:00",
  "updated_at": "2026-01-29T12:00:00"
}
```

**错误响应** (404):
```json
{
  "error": "学生不存在",
  "detail": null,
  "timestamp": "2026-01-29T12:00:00"
}
```

---

### 4. 获取学生列表

**接口地址**: `GET /api/students`

**查询参数**:

| 参数名 | 类型 | 必填 | 默认值 | 说明 |
|--------|------|------|--------|------|
| page | integer | 否 | 1 | 页码 |
| page_size | integer | 否 | 10 | 每页数量 |
| class_name | string | 否 | null | 按班级筛选 |
| skill_level | string | 否 | null | 按技能水平筛选 |

**请求示例**: 
- `GET /api/students?page=1&page_size=10`
- `GET /api/students?class_name=计算机1班`
- `GET /api/students?skill_level=advanced`

**响应示例**:
```json
{
  "students": [
    {
      "id": 1,
      "student_id": "2024001",
      "name": "张三",
      "email": "zhangsan@example.com",
      "class_name": "计算机1班",
      "skill_level": "intermediate",
      "current_chapter": 3,
      "total_experiments_completed": 5,
      "created_at": "2026-01-29T12:00:00",
      "updated_at": "2026-01-29T12:00:00"
    }
  ],
  "total": 10,
  "page": 1,
  "page_size": 10
}
```

---

### 5. 更新学生信息

**接口地址**: `PUT /api/students/{student_id}`

**请求示例**:
```json
{
  "student_id": "2024001",
  "name": "张三",
  "email": "zhangsan_new@example.com",
  "class_name": "计算机1班",
  "skill_level": "advanced",
  "current_chapter": 5,
  "total_experiments_completed": 10
}
```

**响应示例**:
```json
{
  "id": 1,
  "student_id": "2024001",
  "name": "张三",
  "email": "zhangsan_new@example.com",
  "class_name": "计算机1班",
  "skill_level": "advanced",
  "current_chapter": 5,
  "total_experiments_completed": 10,
  "created_at": "2026-01-29T12:00:00",
  "updated_at": "2026-01-29T12:30:00"
}
```

**注意**: `updated_at` 字段会自动更新为当前时间。

---

### 6. 删除学生

**接口地址**: `DELETE /api/students/{student_id}`

**请求示例**: `DELETE /api/students/2024001`

**响应示例**:
```json
{
  "message": "学生删除成功",
  "student_id": "2024001"
}
```

**注意**: 删除学生后，相关的问答记录也会被级联删除（数据库外键约束）。

---

## 错误码说明

| HTTP状态码 | 说明 |
|-----------|------|
| 200 | 请求成功 |
| 404 | 资源不存在（学生不存在） |
| 500 | 服务器内部错误 |
| 503 | 服务不可用（MySQL未启用） |

---

## 使用示例

### Python示例

```python
import requests

base_url = "http://localhost:8000"

# 创建学生
student_data = {
    "student_id": "2024001",
    "name": "张三",
    "email": "zhangsan@example.com",
    "class_name": "计算机1班",
    "skill_level": "intermediate",
    "current_chapter": 3,
    "total_experiments_completed": 5
}

response = requests.post(f"{base_url}/api/students", json=student_data)
if response.status_code == 200:
    student = response.json()
    print(f"创建成功: {student['name']}")

# 获取学生
response = requests.get(f"{base_url}/api/students/2024001")
if response.status_code == 200:
    student = response.json()
    print(f"学生信息: {student['name']}")

# 更新学生
update_data = {
    "student_id": "2024001",
    "name": "张三",
    "email": "zhangsan_new@example.com",
    "class_name": "计算机1班",
    "skill_level": "advanced",
    "current_chapter": 5,
    "total_experiments_completed": 10
}

response = requests.put(f"{base_url}/api/students/2024001", json=update_data)
if response.status_code == 200:
    student = response.json()
    print(f"更新成功: {student['email']}")

# 删除学生
response = requests.delete(f"{base_url}/api/students/2024001")
if response.status_code == 200:
    result = response.json()
    print(f"删除成功: {result['message']}")
```

### JavaScript示例

```javascript
const baseUrl = 'http://localhost:8000';

// 创建学生
async function createStudent() {
    const studentData = {
        student_id: "2024001",
        name: "张三",
        email: "zhangsan@example.com",
        class_name: "计算机1班",
        skill_level: "intermediate",
        current_chapter: 3,
        total_experiments_completed: 5
    };
    
    const response = await fetch(`${baseUrl}/api/students`, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify(studentData)
    });
    
    if (response.ok) {
        const student = await response.json();
        console.log(`创建成功: ${student.name}`);
    }
}

// 获取学生
async function getStudent(studentId) {
    const response = await fetch(`${baseUrl}/api/students/${studentId}`);
    
    if (response.ok) {
        const student = await response.json();
        console.log(`学生信息: ${student.name}`);
    } else if (response.status === 404) {
        console.log('学生不存在');
    }
}

// 更新学生
async function updateStudent(studentId) {
    const updateData = {
        student_id: "2024001",
        name: "张三",
        email: "zhangsan_new@example.com",
        class_name: "计算机1班",
        skill_level: "advanced",
        current_chapter: 5,
        total_experiments_completed: 10
    };
    
    const response = await fetch(`${baseUrl}/api/students/${studentId}`, {
        method: 'PUT',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify(updateData)
    });
    
    if (response.ok) {
        const student = await response.json();
        console.log(`更新成功: ${student.email}`);
    }
}

// 删除学生
async function deleteStudent(studentId) {
    const response = await fetch(`${baseUrl}/api/students/${studentId}`, {
        method: 'DELETE'
    });
    
    if (response.ok) {
        const result = await response.json();
        console.log(`删除成功: ${result.message}`);
    }
}
```

---

## 测试

运行测试脚本：

```bash
python PyCharmMiscProject/api/test_student_management.py
```

测试脚本会测试所有学生管理接口，包括：
- 创建单个学生
- 批量创建学生
- 更新学生信息
- 获取学生列表（带筛选）
- 删除学生
- 验证删除

---

## 注意事项

1. **学号唯一性**: `student_id` 字段在数据库中是唯一的，如果创建重复学号的学生，会更新现有学生信息。

2. **级联删除**: 删除学生时，相关的问答记录也会被删除（数据库外键约束）。

3. **时间戳**: `created_at` 和 `updated_at` 字段由数据库自动管理。

4. **分页**: 获取学生列表时支持分页，建议使用合理的 `page_size` 值以提高性能。

5. **筛选**: 可以通过 `class_name` 和 `skill_level` 参数筛选学生列表。

6. **错误处理**: 所有接口都有完善的错误处理，建议客户端检查HTTP状态码和响应内容。

---

## 更新日志

### v1.0.0 (2026-01-29)

- ✅ 新增创建单个学生接口
- ✅ 新增批量创建学生接口
- ✅ 新增获取单个学生信息接口
- ✅ 新增获取学生列表接口（支持分页和筛选）
- ✅ 新增更新学生信息接口
- ✅ 新增删除学生接口
- ✅ 完善错误处理和异常捕获
- ✅ 添加所有接口的测试脚本
- ✅ 编写完整的API文档

---

## 技术支持

如有问题或建议，请联系开发团队。
