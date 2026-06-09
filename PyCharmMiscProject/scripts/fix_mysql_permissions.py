import mysql.connector
import sys
import os

def fix_mysql_permissions():
    """修复MySQL权限"""
    print("MySQL权限修复工具")
    print("=" * 60)
    
    # 尝试不同的连接方式
    connection_attempts = [
        {
            "name": "直接连接（无密码）",
            "host": "localhost",
            "port": 3306,
            "user": "root",
            "password": ""
        },
        {
            "name": "使用127.0.0.1（无密码）",
            "host": "127.0.0.1",
            "port": 3306,
            "user": "root",
            "password": ""
        },
        {
            "name": "使用localhost（空字符串密码）",
            "host": "localhost",
            "port": 3306,
            "user": "root",
            "password": ""
        }
    ]
    
    conn = None
    for attempt in connection_attempts:
        print(f"\n尝试连接: {attempt['name']}")
        try:
            conn = mysql.connector.connect(
                host=attempt['host'],
                port=attempt['port'],
                user=attempt['user'],
                password=attempt['password']
            )
            print(f"  ✓ 连接成功！")
            break
        except mysql.connector.Error as err:
            print(f"  ✗ 连接失败: {err}")
            continue
    
    if not conn:
        print("\n" + "=" * 60)
        print("无法连接到MySQL服务器")
        print("\n请检查:")
        print("1. MySQL服务是否正在运行")
        print("2. root用户的密码是否正确")
        print("3. 是否有足够的权限执行修复操作")
        return False
    
    try:
        print("\n开始修复MySQL权限...")
        cursor = conn.cursor()
        
        # 查看当前用户权限
        print("\n1. 检查当前root用户权限...")
        cursor.execute("SELECT host, user FROM mysql.user WHERE user='root'")
        users = cursor.fetchall()
        print("  当前root用户记录:")
        for user in users:
            print(f"    - {user[0]}: {user[1]}")
        
        # 授予localhost权限
        print("\n2. 授予root用户localhost权限...")
        try:
            cursor.execute("GRANT ALL PRIVILEGES ON *.* TO 'root'@'localhost' IDENTIFIED BY ''")
            print("  ✓ 授予localhost权限成功")
        except mysql.connector.Error as err:
            print(f"  ⚠ 授予localhost权限失败: {err}")
            print("  可能密码已设置，尝试更新权限...")
            try:
                cursor.execute("GRANT ALL PRIVILEGES ON *.* TO 'root'@'localhost'")
                print("  ✓ 更新localhost权限成功")
            except mysql.connector.Error as err2:
                print(f"  ✗ 更新权限失败: {err2}")
        
        # 授予127.0.0.1权限
        print("\n3. 授予root用户127.0.0.1权限...")
        try:
            cursor.execute("GRANT ALL PRIVILEGES ON *.* TO 'root'@'127.0.0.1' IDENTIFIED BY ''")
            print("  ✓ 授予127.0.0.1权限成功")
        except mysql.connector.Error as err:
            print(f"  ⚠ 授予127.0.0.1权限失败: {err}")
            try:
                cursor.execute("GRANT ALL PRIVILEGES ON *.* TO 'root'@'127.0.0.1'")
                print("  ✓ 更新127.0.0.1权限成功")
            except mysql.connector.Error as err2:
                print(f"  ✗ 更新权限失败: {err2}")
        
        # 授予%权限（所有主机）
        print("\n4. 授予root用户所有主机权限...")
        try:
            cursor.execute("GRANT ALL PRIVILEGES ON *.* TO 'root'@'%' IDENTIFIED BY ''")
            print("  ✓ 授予所有主机权限成功")
        except mysql.connector.Error as err:
            print(f"  ⚠ 授予所有主机权限失败: {err}")
            try:
                cursor.execute("GRANT ALL PRIVILEGES ON *.* TO 'root'@'%'")
                print("  ✓ 更新所有主机权限成功")
            except mysql.connector.Error as err2:
                print(f"  ✗ 更新权限失败: {err2}")
        
        # 刷新权限
        print("\n5. 刷新权限...")
        cursor.execute("FLUSH PRIVILEGES")
        print("  ✓ 权限刷新成功")
        
        # 创建数据库
        print("\n6. 创建database_tutor数据库...")
        cursor.execute("CREATE DATABASE IF NOT EXISTS database_tutor CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
        print("  ✓ 数据库创建成功")
        
        # 关闭连接
        cursor.close()
        conn.close()
        
        print("\n" + "=" * 60)
        print("✓ MySQL权限修复完成！")
        print("\n现在可以正常连接MySQL数据库了。")
        return True
        
    except Exception as e:
        print(f"\n✗ 修复过程中出错: {e}")
        if conn:
            conn.close()
        return False

if __name__ == "__main__":
    success = fix_mysql_permissions()
    sys.exit(0 if success else 1)
