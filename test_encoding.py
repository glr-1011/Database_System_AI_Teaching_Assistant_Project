import requests
import json

# 测试中文编码问题
url = "http://localhost:8000/api/question/offline"
headers = {
    "Content-Type": "application/json; charset=utf-8",
    "Accept": "application/json; charset=utf-8"
}
data = {
    "question": "什么是数据库",
    "student_id": "test123",
    "session_id": "session123"
}

print("发送的问题:", data["question"])
print("问题编码:", data["question"].encode("utf-8"))

# 明确使用 UTF-8 编码发送请求体
response = requests.post(url, headers=headers, data=json.dumps(data, ensure_ascii=False).encode('utf-8'))

print("\n响应状态码:", response.status_code)
print("响应内容:", response.text)
