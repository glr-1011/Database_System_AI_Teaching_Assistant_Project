import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infrastructure.database.mysql.mysql_manager import MySQLManager

def create_database():
    """创建数据库"""
    try:
        mysql_manager = MySQLManager()
        
        if not mysql_manager.enabled:
            print("✗ MySQL连接失败，请检查MySQL服务是否启动")
            print("✗ 请确保.env文件中的MySQL配置正确")
            return False
        
        # 创建数据库
        query = """
            CREATE DATABASE IF NOT EXISTS database_tutor 
            CHARACTER SET utf8mb4 
            COLLATE utf8mb4_unicode_ci
        """
        result = mysql_manager.execute_query(query)
        
        if result:
            print("✓ 数据库 database_tutor 创建成功")
            return True
        else:
            print("✗ 数据库创建失败")
            return False
            
    except Exception as e:
        print(f"✗ 创建数据库时出错: {e}")
        return False

if __name__ == "__main__":
    print("开始创建数据库...")
    success = create_database()
    if success:
        print("\n数据库创建完成！")
    else:
        print("\n数据库创建失败，请检查MySQL配置和服务状态")
