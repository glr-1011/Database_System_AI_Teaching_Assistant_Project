import time
import requests
import json
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# API基础URL
API_BASE_URL = "http://localhost:8000"

# 测试用例
TEST_CASES = [
    {
        "name": "普通问答",
        "url": f"{API_BASE_URL}/api/question",
        "method": "POST",
        "data": {
            "student_id": "test_student",
            "question": "什么是数据库?",
            "session_id": "test_session_1"
        },
        "timeout": 30
    },
    {
        "name": "选择题问答",
        "url": f"{API_BASE_URL}/api/question/choice",
        "method": "POST",
        "data": {
            "student_id": "test_student",
            "question": "下列哪个不是SQL的DDL语句?",
            "options": ["CREATE", "ALTER", "INSERT", "DROP"],
            "session_id": "test_session_2"
        },
        "timeout": 30
    },
    {
        "name": "填空题问答",
        "url": f"{API_BASE_URL}/api/question/fill-blank",
        "method": "POST",
        "data": {
            "student_id": "test_student",
            "question": "SQL中用于查询数据的语句是_____",
            "blank_count": 1,
            "session_id": "test_session_3"
        },
        "timeout": 30
    },
    {
        "name": "会话历史",
        "url": f"{API_BASE_URL}/api/question/history/test_session_1",
        "method": "GET",
        "timeout": 10
    },
    {
        "name": "学生问题历史",
        "url": f"{API_BASE_URL}/api/question/student/test_student",
        "method": "GET",
        "timeout": 10
    },
    {
        "name": "SQL生成",
        "url": f"{API_BASE_URL}/api/question/sql/generate",
        "method": "POST",
        "data": {
            "student_id": "test_student",
            "question": "查询所有学生的姓名和年龄",
            "table_schema": "students(id INT, name VARCHAR(50), age INT, gender VARCHAR(10))",
            "session_id": "test_session_4"
        },
        "timeout": 20
    },
    {
        "name": "SQL评估",
        "url": f"{API_BASE_URL}/api/question/sql/evaluate",
        "method": "POST",
        "data": {
            "student_id": "test_student",
            "question": "查询所有学生的姓名和年龄",
            "student_sql": "SELECT name, age FROM students",
            "table_schema": "students(id INT, name VARCHAR(50), age INT, gender VARCHAR(10))",
            "session_id": "test_session_5"
        },
        "timeout": 20
    },
    {
        "name": "离线问答",
        "url": f"{API_BASE_URL}/api/question/offline",
        "method": "POST",
        "data": {
            "student_id": "test_student",
            "question": "什么是数据库?",
            "session_id": "test_session_6"
        },
        "timeout": 15
    }
]

def test_api_endpoint(test_case):
    """测试单个API端点"""
    name = test_case["name"]
    url = test_case["url"]
    method = test_case["method"]
    timeout = test_case.get("timeout", 30)
    
    logger.info(f"开始测试: {name}")
    logger.info(f"URL: {url}")
    
    start_time = time.time()
    
    try:
        if method == "POST":
            data = test_case.get("data", {})
            response = requests.post(
                url, 
                json=data, 
                timeout=timeout,
                headers={"Content-Type": "application/json"}
            )
        else:
            response = requests.get(url, timeout=timeout)
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        logger.info(f"测试完成: {name} - 耗时: {elapsed_time:.2f}秒")
        logger.info(f"状态码: {response.status_code}")
        
        try:
            response_data = response.json()
            logger.info(f"响应: {json.dumps(response_data, ensure_ascii=False, indent=2)[:500]}...")
        except json.JSONDecodeError:
            logger.info(f"响应: {response.text[:500]}...")
        
        return {
            "name": name,
            "url": url,
            "status_code": response.status_code,
            "elapsed_time": elapsed_time,
            "success": response.status_code < 400
        }
        
    except requests.exceptions.Timeout:
        end_time = time.time()
        elapsed_time = end_time - start_time
        logger.error(f"测试失败: {name} - 超时 (耗时: {elapsed_time:.2f}秒)")
        return {
            "name": name,
            "url": url,
            "status_code": 408,
            "elapsed_time": elapsed_time,
            "success": False
        }
    except Exception as e:
        end_time = time.time()
        elapsed_time = end_time - start_time
        logger.error(f"测试失败: {name} - 错误: {str(e)} (耗时: {elapsed_time:.2f}秒)")
        return {
            "name": name,
            "url": url,
            "status_code": 500,
            "elapsed_time": elapsed_time,
            "success": False
        }

def main():
    """主测试函数"""
    logger.info("开始API性能测试")
    logger.info(f"测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"API基础URL: {API_BASE_URL}")
    logger.info("=" * 80)
    
    results = []
    
    for test_case in TEST_CASES:
        result = test_api_endpoint(test_case)
        results.append(result)
        logger.info("-" * 80)
    
    # 汇总结果
    logger.info("测试结果汇总")
    logger.info("=" * 80)
    
    total_tests = len(results)
    successful_tests = sum(1 for r in results if r["success"])
    failed_tests = total_tests - successful_tests
    
    logger.info(f"总测试数: {total_tests}")
    logger.info(f"成功: {successful_tests}")
    logger.info(f"失败: {failed_tests}")
    logger.info("-" * 80)
    
    # 按耗时排序
    results.sort(key=lambda x: x["elapsed_time"], reverse=True)
    
    logger.info("耗时排名")
    for i, result in enumerate(results, 1):
        status = "✓" if result["success"] else "✗"
        logger.info(f"{i}. {status} {result['name']} - {result['elapsed_time']:.2f}秒 - 状态码: {result['status_code']}")
    
    logger.info("=" * 80)
    logger.info("测试完成")

if __name__ == "__main__":
    main()