import sys
sys.path.append('PyCharmMiscProject')

from config.database_config import DatabaseConfig
import mysql.connector

conn = mysql.connector.connect(
    host=DatabaseConfig.MYSQL_HOST,
    user=DatabaseConfig.MYSQL_USER,
    password=DatabaseConfig.MYSQL_PASSWORD,
    database=DatabaseConfig.MYSQL_DATABASE,
    charset='utf8mb4'
)

cursor = conn.cursor()
cursor.execute('DESCRIBE question_logs')
result = cursor.fetchall()

print('question_logs表结构:')
for row in result:
    print(f"  {row[0]}: {row[1]}")

cursor.close()
conn.close()
