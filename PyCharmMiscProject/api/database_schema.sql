-- 数据库课程AI助教系统 - 数据库表结构
-- 数据库: database_tutor
-- 字符集: utf8mb4
-- 排序规则: utf8mb4_unicode_ci

-- 创建数据库（如果不存在）
CREATE DATABASE IF NOT EXISTS `database_tutor` 
CHARACTER SET utf8mb4 
COLLATE utf8mb4_unicode_ci;

USE `database_tutor`;

-- 删除旧表（如果需要重新创建）
-- DROP TABLE IF EXISTS `question_logs`;
-- DROP TABLE IF EXISTS `experiment_progress`;
-- DROP TABLE IF EXISTS `students`;

-- 1. 学生表 (students)
CREATE TABLE IF NOT EXISTS `students` (
    `id` INT AUTO_INCREMENT PRIMARY KEY COMMENT '学生数据库ID',
    `student_id` VARCHAR(50) NOT NULL UNIQUE COMMENT '学号',
    `name` VARCHAR(100) NOT NULL COMMENT '姓名',
    `email` VARCHAR(100) DEFAULT NULL COMMENT '邮箱',
    `class_name` VARCHAR(50) DEFAULT NULL COMMENT '班级',
    `skill_level` VARCHAR(20) DEFAULT 'beginner' COMMENT '技能水平',
    `current_chapter` INT DEFAULT 1 COMMENT '当前学习章节',
    `total_experiments_completed` INT DEFAULT 0 COMMENT '完成实验总数',
    `created_at` DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    `updated_at` DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
    
    INDEX `idx_student_id` (`student_id`),
    INDEX `idx_class_name` (`class_name`),
    INDEX `idx_skill_level` (`skill_level`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='学生信息表';

-- 2. 问题日志表 (question_logs)
CREATE TABLE IF NOT EXISTS `question_logs` (
    `id` INT AUTO_INCREMENT PRIMARY KEY COMMENT '问题数据库ID',
    `student_id` VARCHAR(50) NOT NULL COMMENT '学号',
    `question` TEXT NOT NULL COMMENT '问题内容',
    `answer` TEXT DEFAULT NULL COMMENT 'AI回答',
    `session_id` VARCHAR(100) DEFAULT NULL COMMENT '会话ID',
    `chapter` INT DEFAULT NULL COMMENT '相关章节',
    `is_resolved` BOOLEAN DEFAULT FALSE COMMENT '是否已解决',
    `created_at` DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '提问时间',
    `answered_at` DATETIME DEFAULT NULL COMMENT '回答时间',
    
    INDEX `idx_student_id` (`student_id`),
    INDEX `idx_session_id` (`session_id`),
    INDEX `idx_created_at` (`created_at`),
    INDEX `idx_chapter` (`chapter`),
    FOREIGN KEY (`student_id`) REFERENCES `students`(`student_id`) ON DELETE CASCADE ON UPDATE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='问题日志表';

-- 3. 实验进度表 (experiment_progress)
CREATE TABLE IF NOT EXISTS `experiment_progress` (
    `id` INT AUTO_INCREMENT PRIMARY KEY COMMENT '实验进度ID',
    `student_id` VARCHAR(50) NOT NULL COMMENT '学号',
    `experiment_id` INT NOT NULL COMMENT '实验ID',
    `experiment_name` VARCHAR(200) NOT NULL DEFAULT NULL COMMENT '实验名称',
    `chapter` INT DEFAULT NULL COMMENT '章节',
    `status` VARCHAR(20) DEFAULT 'not_started' COMMENT '状态: not_started, in_progress, completed',
    `score` DECIMAL(5,2) DEFAULT NULL COMMENT '分数',
    `start_time` DATETIME DEFAULT NULL COMMENT '开始时间',
    `end_time` DATETIME DEFAULT NULL COMMENT '结束时间',
    `created_at` DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    `updated_at` DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
    
    UNIQUE KEY `uk_student_experiment` (`student_id`, `experiment_id`),
    INDEX `idx_student_id` (`student_id`),
    INDEX `idx_experiment_id` (`experiment_id`),
    INDEX `idx_status` (`status`),
    FOREIGN KEY (`student_id`) REFERENCES `students`(`student_id`) ON DELETE CASCADE ON UPDATE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='实验进度表';

-- 4. 题目表 (question_items)
CREATE TABLE IF NOT EXISTS `question_items` (
    `id` INT AUTO_INCREMENT PRIMARY KEY COMMENT '题目数据库ID',
    `student_id` VARCHAR(50) NOT NULL COMMENT '学号',
    `question` TEXT NOT NULL COMMENT '题目内容',
    `question_type` VARCHAR(50) NOT NULL COMMENT '题目类型',
    `answer` TEXT DEFAULT NULL COMMENT '解答',
    `chapter` INT DEFAULT NULL COMMENT '相关章节',
    `created_at` DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    `updated_at` DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
    
    INDEX `idx_student_id` (`student_id`),
    INDEX `idx_question_type` (`question_type`),
    INDEX `idx_chapter` (`chapter`),
    INDEX `idx_created_at` (`created_at`),
    FOREIGN KEY (`student_id`) REFERENCES `students`(`student_id`) ON DELETE CASCADE ON UPDATE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='题目表';

-- 查看表结构
SHOW CREATE TABLE `question_items`;

-- 插入测试数据（可选）
-- INSERT INTO `students` (`student_id`, `name`, `email`, `class_name`, `skill_level`, `current_chapter`, `total_experiments_completed`) VALUES
-- ('2024001', '张三', 'zhangsan@example.com', '计算机1班', 'intermediate', 3, 5),
-- ('2024002', '李四', 'lisi@example.com', '计算机2班', 'beginner', 1, 0);

-- 查看表结构
SHOW CREATE TABLE `students`;
SHOW CREATE TABLE `question_logs`;
SHOW CREATE TABLE `experiment_progress`;

-- 查看表数据
-- SELECT * FROM `students`;
-- SELECT * FROM `question_logs`;
-- SELECT * FROM `experiment_progress`;
