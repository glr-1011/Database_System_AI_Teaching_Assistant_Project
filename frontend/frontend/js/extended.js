// 扩展功能模块

// 本地存储管理
const Storage = {
    // 收藏管理
    getFavorites: function(type = 'questions') {
        const key = `favorites_${type}`;
        const data = localStorage.getItem(key);
        return data ? JSON.parse(data) : [];
    },
    
    addFavorite: function(type, item) {
        const favorites = this.getFavorites(type);
        const exists = favorites.some(f => f.id === item.id);
        if (!exists) {
            favorites.push({
                ...item,
                favoriteTime: new Date().toISOString()
            });
            localStorage.setItem(`favorites_${type}`, JSON.stringify(favorites));
            return true;
        }
        return false;
    },
    
    removeFavorite: function(type, id) {
        const favorites = this.getFavorites(type);
        const filtered = favorites.filter(f => f.id !== id);
        localStorage.setItem(`favorites_${type}`, JSON.stringify(filtered));
    },
    
    isFavorite: function(type, id) {
        const favorites = this.getFavorites(type);
        return favorites.some(f => f.id === id);
    }
};

// 题目练习功能
const PracticeModule = {
    currentQuestion: null,
    
    init: function() {
        document.getElementById('loadQuestions')?.addEventListener('click', () => this.loadQuestions());
        document.getElementById('createQuestion')?.addEventListener('click', () => this.showCreateModal());
        document.getElementById('submitAnswer')?.addEventListener('click', () => this.submitAnswer());
        document.getElementById('favoriteQuestion')?.addEventListener('click', () => this.favoriteCurrentQuestion());
        
        // 模态框关闭
        document.querySelectorAll('.modal-close').forEach(btn => {
            btn.addEventListener('click', () => this.closeModal());
        });
    },
    
    async loadQuestions() {
        const type = document.getElementById('questionTypeFilter').value;
        const chapter = document.getElementById('chapterFilter').value;
        const listContainer = document.getElementById('questionList');
        
        listContainer.innerHTML = '<div class="loading">加载中...</div>';
        
        try {
            let url = `${API_BASE_URL}/question-item`;
            if (type) {
                url = `${API_BASE_URL}/question-item/type/${type}`;
            } else if (chapter) {
                url = `${API_BASE_URL}/question-item/chapter/${chapter}`;
            } else {
                // 获取当前学生的题目
                url = `${API_BASE_URL}/question-item/student/${state.studentId}`;
            }
            
            const response = await fetch(url);
            if (!response.ok) throw new Error('加载失败');
            
            const data = await response.json();
            const questions = data.question_items || [];
            
            if (questions.length === 0) {
                listContainer.innerHTML = `
                    <div class="empty-state">
                        <span class="empty-icon">📝</span>
                        <p>暂无题目</p>
                    </div>
                `;
                return;
            }
            
            listContainer.innerHTML = questions.map(q => this.renderQuestionCard(q)).join('');
            
            // 绑定点击事件
            document.querySelectorAll('.question-card').forEach(card => {
                card.addEventListener('click', () => {
                    const id = card.dataset.id;
                    const question = questions.find(q => q.id == id);
                    this.showQuestionModal(question);
                });
            });
            
        } catch (error) {
            console.error('加载题目失败:', error);
            listContainer.innerHTML = `
                <div class="empty-state">
                    <span class="empty-icon">❌</span>
                    <p>加载失败，请重试</p>
                </div>
            `;
        }
    },
    
    renderQuestionCard(question) {
        const typeMap = {
            'choice': '选择题',
            'fill': '填空题',
            'sql': 'SQL编写',
            'design': '数据库设计'
        };
        
        return `
            <div class="question-card" data-id="${question.id}">
                <div class="question-card-header">
                    <span class="question-type-badge ${question.question_type}">
                        ${typeMap[question.question_type] || question.question_type}
                    </span>
                    <span class="question-chapter">第${question.chapter}章</span>
                </div>
                <div class="question-card-title">${question.question}</div>
                <div class="question-card-meta">
                    <span>创建时间: ${new Date(question.created_at).toLocaleDateString()}</span>
                    ${Storage.isFavorite('questions', question.id) ? '<span>⭐ 已收藏</span>' : ''}
                </div>
            </div>
        `;
    },
    
    showQuestionModal(question) {
        this.currentQuestion = question;
        const modal = document.getElementById('questionModal');
        const modalBody = document.getElementById('modalBody');
        
        // 提取选项（如果是选择题）
        let options = [];
        if (question.question_type === 'choice') {
            if (question.options && question.options.length > 0) {
                options = question.options;
            } else {
                // 从题目文本中提取选项
                options = this.extractOptionsFromQuestion(question.question);
                if (options.length === 0) {
                    options = ['选项A', '选项B', '选项C', '选项D'];
                }
            }
            // 保存提取的选项到题目对象
            question.options = options;
        }
        
        let content = `
            <div class="question-content">
                <h4>题目</h4>
                <p>${question.question}</p>
            </div>
        `;
        
        if (question.question_type === 'choice') {
            content += `
                <div class="question-content">
                    <h4>选项</h4>
                    <div class="question-options">
                        ${options.map((opt, idx) => `
                            <div class="option-item" data-option="${idx}">
                                ${String.fromCharCode(65 + idx)}. ${opt}
                            </div>
                        `).join('')}
                    </div>
                </div>
            `;
        } else if (question.question_type === 'fill' || question.question_type === 'sql') {
            content += `
                <div class="question-content">
                    <h4>你的答案</h4>
                    <textarea class="answer-input" id="userAnswer" rows="6" placeholder="请输入你的答案..."></textarea>
                </div>
            `;
        }
        
        modalBody.innerHTML = content;
        
        // 绑定选项点击事件
        document.querySelectorAll('.option-item').forEach(item => {
            item.addEventListener('click', function() {
                document.querySelectorAll('.option-item').forEach(i => i.classList.remove('selected'));
                this.classList.add('selected');
            });
        });
        
        modal.classList.add('active');
    },
    
    extractOptionsFromQuestion(questionText) {
        const options = [];
        
        // 方法1：按行匹配选项（选项在不同行的情况）
        const lines = questionText.split('\n');
        for (const line of lines) {
            const trimmed = line.trim();
            // 匹配格式：A. xxx 或 A) xxx 或 A、xxx
            const match = trimmed.match(/^([ABCD])[．.、)]\s*(.+)$/);
            if (match) {
                const content = match[2].trim();
                if (content && !options.includes(content)) {
                    options.push(content);
                }
            }
        }
        
        // 方法2：如果方法1没有匹配到或只匹配到部分，尝试方法2（选项在同一行）
        if (!options || options.length < 2) {
            // 匹配格式：A. xxx B. xxx C. xxx D. xxx
            const pattern = /([ABCD])[．.、)]\s*([^。，,、\n]+?)(?=\s*[ABCD][．.、)]|\s*$|。|，|、|\s*\n)/g;
            let match;
            while ((match = pattern.exec(questionText)) !== null) {
                const content = match[2].trim();
                if (content && !options.includes(content)) {
                    options.push(content);
                }
            }
        }
        
        // 方法3：基于位置分割
        if (options.length < 2) {
            const optionMarkers = [];
            for (const marker of ['A.', 'A)', 'A、', 'B.', 'B)', 'B、', 'C.', 'C)', 'C、', 'D.', 'D)', 'D、']) {
                const idx = questionText.indexOf(marker);
                if (idx !== -1) {
                    optionMarkers.push({idx, marker});
                }
            }
            
            // 按位置排序
            optionMarkers.sort((a, b) => a.idx - b.idx);
            
            // 提取每个选项的内容
            for (let i = 0; i < optionMarkers.length; i++) {
                const {idx, marker} = optionMarkers[i];
                const start = idx + marker.length;
                const end = i < optionMarkers.length - 1 ? optionMarkers[i + 1].idx : questionText.length;
                
                let content = questionText.substring(start, end).trim();
                // 去除换行和多余空格
                content = content.replace(/\s+/g, ' ').trim();
                if (content && !options.includes(content)) {
                    options.push(content);
                }
            }
        }
        
        return options;
    },
    
    async submitAnswer() {
        if (!this.currentQuestion) return;
        
        let userAnswer = null;
        
        if (this.currentQuestion.question_type === 'choice') {
            const selected = document.querySelector('.option-item.selected');
            if (!selected) {
                alert('请选择一个选项');
                return;
            }
            userAnswer = selected.dataset.option;
        } else {
            userAnswer = document.getElementById('userAnswer')?.value;
            if (!userAnswer || !userAnswer.trim()) {
                alert('请输入答案');
                return;
            }
        }
        
        // 显示加载状态
        const modalBody = document.getElementById('modalBody');
        const submitBtn = document.getElementById('submitAnswer');
        const originalText = submitBtn.textContent;
        submitBtn.textContent = '评估中...';
        submitBtn.disabled = true;
        
        try {
            // 准备选项数据（如果是选择题）
            let options = [];
            if (this.currentQuestion.question_type === 'choice') {
                options = this.currentQuestion.options || ['选项A', '选项B', '选项C', '选项D'];
            }
            
            // 调用后端评估API
            const evaluationResult = await API.submitAnswer({
                question: this.currentQuestion.question,
                question_type: this.currentQuestion.question_type,
                user_answer: userAnswer,
                options: options,
                reference_answer: this.currentQuestion.answer || ''
            });
            
            // 显示评估结果
            let resultContent = `
                <div class="question-content">
                    <h4>评估结果</h4>
                    <div class="evaluation-result ${evaluationResult.is_correct ? 'correct' : 'incorrect'}">
                        <p><strong>${evaluationResult.is_correct ? '✓ 回答正确' : '✗ 回答错误'}</strong></p>
                        <p>${evaluationResult.evaluation}</p>
                    </div>
                </div>
            `;
            
            // 如果有参考答案，显示它
            if (evaluationResult.answer) {
                resultContent += `
                    <div class="question-content">
                        <h4>参考答案</h4>
                        <div style="padding: 12px; background: var(--bg-tertiary); border-radius: var(--radius-sm);">
                            ${evaluationResult.answer}
                        </div>
                    </div>
                `;
            }
            
            // 如果是选择题，标记用户选择和正确答案
            if (this.currentQuestion.question_type === 'choice' && evaluationResult.correct_answer) {
                const correctIndex = options.indexOf(evaluationResult.correct_answer);
                const userIndex = parseInt(userAnswer);
                
                document.querySelectorAll('.option-item').forEach((item, idx) => {
                    if (idx === correctIndex) {
                        item.classList.add('correct');
                    }
                    if (idx === userIndex) {
                        item.classList.add(evaluationResult.is_correct ? 'correct' : 'incorrect');
                    }
                });
            }
            
            modalBody.insertAdjacentHTML('beforeend', resultContent);
            
        } catch (error) {
            console.error('提交答案失败:', error);
            alert('评估失败，请重试');
        } finally {
            submitBtn.textContent = originalText;
            submitBtn.disabled = false;
        }
    },
    
    favoriteCurrentQuestion() {
        if (!this.currentQuestion) return;
        
        const added = Storage.addFavorite('questions', {
            id: this.currentQuestion.id,
            question: this.currentQuestion.question,
            type: this.currentQuestion.question_type,
            chapter: this.currentQuestion.chapter
        });
        
        if (added) {
            alert('收藏成功！');
            document.getElementById('favoriteQuestion').textContent = '⭐ 已收藏';
        } else {
            alert('已经收藏过了');
        }
    },
    
    showCreateModal() {
        alert('创建题目功能开发中...');
    }
};

// SQL编辑器功能
const SQLEditorModule = {
    init: function() {
        document.getElementById('runSQL')?.addEventListener('click', () => this.runSQL());
        document.getElementById('evaluateSQL')?.addEventListener('click', () => this.evaluateSQL());
        document.getElementById('clearSQL')?.addEventListener('click', () => this.clearSQL());
        document.getElementById('sqlProblemSelect')?.addEventListener('change', (e) => this.loadSQLProblem(e.target.value));
        
        this.loadSQLProblems();
    },
    
    async loadSQLProblems() {
        const select = document.getElementById('sqlProblemSelect');
        if (!select) return;
        
        try {
            const response = await fetch(`${API_BASE_URL}/question-item/type/sql`);
            if (response.ok) {
                const data = await response.json();
                const problems = data.question_items || [];
                
                select.innerHTML = '<option value="">选择SQL题目...</option>' +
                    problems.map(p => `<option value="${p.id}">${p.question}</option>`).join('');
            }
        } catch (error) {
            console.error('加载SQL题目失败:', error);
        }
    },
    
    async loadSQLProblem(id) {
        if (!id) {
            document.getElementById('sqlProblemDesc').innerHTML = '<p>请选择一个SQL题目或输入自定义查询</p>';
            return;
        }
        
        try {
            const response = await fetch(`${API_BASE_URL}/question-item/${id}`);
            if (response.ok) {
                const data = await response.json();
                const problem = data.question_item;
                
                document.getElementById('sqlProblemDesc').innerHTML = `
                    <h4>${problem.question}</h4>
                    <p style="margin-top: 12px; color: var(--text-secondary);">
                        ${problem.description || '请根据题目要求编写SQL语句'}
                    </p>
                `;
            }
        } catch (error) {
            console.error('加载题目详情失败:', error);
        }
    },
    
    async runSQL() {
        const sql = document.getElementById('sqlEditor').value.trim();
        if (!sql) {
            alert('请输入SQL语句');
            return;
        }
        
        const resultDiv = document.getElementById('sqlResult');
        resultDiv.innerHTML = '<div class="loading">执行中...</div>';
        
        // 模拟SQL执行（实际需要后端支持）
        setTimeout(() => {
            resultDiv.innerHTML = `
                <div style="color: var(--success-color); margin-bottom: 12px;">
                    ✓ SQL执行成功
                </div>
                <table class="sql-result-table">
                    <thead>
                        <tr>
                            <th>id</th>
                            <th>name</th>
                            <th>age</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td>1</td>
                            <td>张三</td>
                            <td>20</td>
                        </tr>
                        <tr>
                            <td>2</td>
                            <td>李四</td>
                            <td>22</td>
                        </tr>
                    </tbody>
                </table>
                <div style="margin-top: 12px; font-size: 12px; color: var(--text-tertiary);">
                    查询返回 2 行数据
                </div>
            `;
        }, 1000);
    },
    
    async evaluateSQL() {
        const sql = document.getElementById('sqlEditor').value.trim();
        if (!sql) {
            alert('请输入SQL语句');
            return;
        }
        
        const resultDiv = document.getElementById('sqlResult');
        resultDiv.innerHTML = '<div class="loading">评估中...</div>';
        
        // 模拟SQL评估（实际需要后端支持）
        setTimeout(() => {
            resultDiv.innerHTML = `
                <div class="sql-evaluation">
                    <div class="evaluation-score">评分: 85/100</div>
                    <div class="evaluation-feedback">
                        <p><strong>优点:</strong></p>
                        <ul>
                            <li>SQL语法正确</li>
                            <li>查询逻辑清晰</li>
                        </ul>
                        <p style="margin-top: 12px;"><strong>改进建议:</strong></p>
                        <ul>
                            <li>可以添加索引优化查询性能</li>
                            <li>建议使用JOIN代替子查询</li>
                        </ul>
                    </div>
                </div>
            `;
        }, 1500);
    },
    
    clearSQL() {
        document.getElementById('sqlEditor').value = '';
        document.getElementById('sqlResult').innerHTML = `
            <div class="empty-state">
                <span class="empty-icon">⚡</span>
                <p>点击"运行"执行SQL语句</p>
            </div>
        `;
    }
};

// 收藏功能
const FavoritesModule = {
    init: function() {
        // 标签切换
        document.querySelectorAll('.tab-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                const tab = btn.dataset.tab;
                this.switchTab(tab);
            });
        });
        
        this.loadFavorites();
    },
    
    switchTab(tab) {
        document.querySelectorAll('.tab-btn').forEach(btn => {
            btn.classList.toggle('active', btn.dataset.tab === tab);
        });
        
        document.querySelectorAll('.tab-content').forEach(content => {
            content.classList.toggle('active', content.id === `${tab}-tab`);
        });
        
        this.loadFavorites();
    },
    
    loadFavorites() {
        this.loadFavoriteQuestions();
        this.loadFavoriteQA();
    },
    
    loadFavoriteQuestions() {
        const container = document.getElementById('favoriteQuestions');
        const favorites = Storage.getFavorites('questions');
        
        if (favorites.length === 0) {
            container.innerHTML = `
                <div class="empty-state">
                    <span class="empty-icon">⭐</span>
                    <p>暂无收藏的题目</p>
                </div>
            `;
            return;
        }
        
        container.innerHTML = favorites.map(item => `
            <div class="favorite-item">
                <div class="favorite-content">
                    <div class="favorite-title">${item.question}</div>
                    <div class="favorite-meta">
                        类型: ${item.type} | 章节: 第${item.chapter}章 | 
                        收藏时间: ${new Date(item.favoriteTime).toLocaleDateString()}
                    </div>
                </div>
                <div class="favorite-actions">
                    <button class="btn-small" onclick="viewFavoriteQuestion(${item.id})">查看</button>
                    <button class="btn-small" onclick="removeFavoriteQuestion(${item.id})">取消收藏</button>
                </div>
            </div>
        `).join('');
    },
    
    loadFavoriteQA() {
        const container = document.getElementById('favoriteQA');
        const favorites = Storage.getFavorites('qa');
        
        if (favorites.length === 0) {
            container.innerHTML = `
                <div class="empty-state">
                    <span class="empty-icon">⭐</span>
                    <p>暂无收藏的问答</p>
                </div>
            `;
            return;
        }
        
        container.innerHTML = favorites.map(item => `
            <div class="favorite-item">
                <div class="favorite-content">
                    <div class="favorite-title">${item.question}</div>
                    <div class="favorite-meta">
                        收藏时间: ${new Date(item.favoriteTime).toLocaleDateString()}
                    </div>
                </div>
                <div class="favorite-actions">
                    <button class="btn-small" onclick="viewFavoriteQA('${item.id}')">查看</button>
                    <button class="btn-small" onclick="removeFavoriteQA('${item.id}')">取消收藏</button>
                </div>
            </div>
        `).join('');
    }
};

// 学习推荐功能
const RecommendModule = {
    init: function() {
        this.loadRecommendations();
    },
    
    async loadRecommendations() {
        // 加载学习进度
        this.updateProgress();
        
        // 加载推荐内容
        this.loadRecommendedTopics();
        this.loadRecommendedQuestions();
        this.loadLearningAdvice();
    },
    
    updateProgress() {
        // 模拟数据（实际应从后端获取）
        document.getElementById('learningProgress').textContent = '65%';
        document.getElementById('currentChapter').textContent = '第3章';
        document.getElementById('masteryLevel').textContent = '中级';
    },
    
    loadRecommendedTopics() {
        const container = document.getElementById('recommendedTopics');
        
        const topics = [
            {
                title: '数据库规范化理论',
                desc: '根据你的学习进度，建议学习第三范式和BCNF',
                keyword: '规范化理论'
            },
            {
                title: 'SQL高级查询',
                desc: '掌握子查询、联合查询等高级技巧',
                keyword: 'SQL高级查询'
            },
            {
                title: '事务与并发控制',
                desc: '理解ACID特性和锁机制',
                keyword: '事务管理'
            }
        ];
        
        container.innerHTML = topics.map(topic => `
            <div class="recommend-item">
                <div class="recommend-title">${topic.title}</div>
                <div class="recommend-desc">${topic.desc}</div>
                <div class="recommend-actions">
                    <button class="btn-small" onclick="askAboutTopic('${topic.keyword}')">了解更多</button>
                </div>
            </div>
        `).join('');
    },
    
    loadRecommendedQuestions() {
        const container = document.getElementById('recommendedQuestions');
        
        const questions = [
            {
                title: 'SQL JOIN查询练习',
                desc: '巩固多表连接查询的知识点'
            },
            {
                title: '索引优化练习',
                desc: '学习如何创建和使用索引提升查询性能'
            }
        ];
        
        container.innerHTML = questions.map(q => `
            <div class="recommend-item">
                <div class="recommend-title">${q.title}</div>
                <div class="recommend-desc">${q.desc}</div>
                <div class="recommend-actions">
                    <button class="btn-small" onclick="switchPage('practice')">开始练习</button>
                </div>
            </div>
        `).join('');
    },
    
    loadLearningAdvice() {
        const container = document.getElementById('learningAdvice');
        
        const advice = [
            { icon: '👍', text: '你在SQL基础查询方面表现优秀，继续保持！' },
            { icon: '📖', text: '建议加强事务和并发控制的学习' },
            { icon: '⚡', text: '多做SQL优化相关的练习题' },
            { icon: '💡', text: '尝试完成一个完整的数据库设计项目' }
        ];
        
        container.innerHTML = advice.map(item => `
            <div class="advice-item">
                <span class="advice-icon">${item.icon}</span>
                <span class="advice-text">${item.text}</span>
            </div>
        `).join('');
    }
};

// 全局函数
window.askAboutTopic = function(topic) {
    switchPage('chat');
    document.getElementById('questionInput').value = `请详细介绍一下${topic}`;
    document.getElementById('sendBtn').click();
};

window.viewFavoriteQuestion = function(id) {
    switchPage('practice');
    // 触发加载并显示该题目
};

window.removeFavoriteQuestion = function(id) {
    Storage.removeFavorite('questions', id);
    FavoritesModule.loadFavorites();
};

window.viewFavoriteQA = function(id) {
    switchPage('chat');
    // 显示该问答
};

window.removeFavoriteQA = function(id) {
    Storage.removeFavorite('qa', id);
    FavoritesModule.loadFavorites();
};

// 初始化扩展功能
document.addEventListener('DOMContentLoaded', () => {
    PracticeModule.init();
    SQLEditorModule.init();
    FavoritesModule.init();
    RecommendModule.init();
    CoursewareModule.init();
});

// 课件查看功能
const CoursewareModule = {
    coursewares: [
        {
            id: 1,
            title: 'Chapter 1: Introduction',
            filename: 'Chapter+1(introduction).pdf',
            chapter: 1
        },
        {
            id: 2,
            title: 'Chapter 2: 关系数据模型',
            filename: 'Chapter+2(关系数据模型)-学生版.pdf',
            chapter: 2
        },
        {
            id: 3,
            title: 'Chapter 3-1: SQL-DDL',
            filename: 'Chapter+3-1+(SQL-DDL).pdf',
            chapter: 3
        },
        {
            id: 4,
            title: 'Chapter 3-2: SQL-Query',
            filename: 'Chapter+3-2+(SQL-Query).pdf',
            chapter: 3
        },
        {
            id: 5,
            title: 'Chapter 3-3: DML-view-trigger',
            filename: 'Chapter+3-3+(DML-view-trigger).pdf',
            chapter: 3
        },
        {
            id: 6,
            title: 'Chapter 3-4: SQL-programming',
            filename: 'Chapter+3-4+(SQL-programming).pdf',
            chapter: 3
        },
        {
            id: 7,
            title: 'Chapter 4: Relational Theory',
            filename: 'Chapter+4+(Relational+Theory).pdf',
            chapter: 4
        },
        {
            id: 8,
            title: 'Chapter 5: DB Design',
            filename: 'Chapter+5(DB+Design).pdf',
            chapter: 5
        },
        {
            id: 9,
            title: 'Chapter 6-8: DB安全性,并发，恢复',
            filename: 'Chapter+6-8(DB安全性,并发，恢复).pdf',
            chapter: 6
        }
    ],
    
    currentFilename: '',
    
    init: function() {
        this.loadCoursewareList();
        this.bindEvents();
    },
    
    loadCoursewareList() {
        const container = document.getElementById('coursewareList');
        
        container.innerHTML = this.coursewares.map(courseware => `
            <div class="courseware-item" data-id="${courseware.id}" data-filename="${courseware.filename}" onclick="CoursewareModule.selectCourseware(this, '${courseware.filename}', '${courseware.title}')">
                <div class="courseware-info">
                    <div class="courseware-title">${courseware.title}</div>
                    <div class="courseware-meta">章节: 第${courseware.chapter}章</div>
                </div>
            </div>
        `).join('');
    },
    
    bindEvents() {
        document.getElementById('downloadCourseware')?.addEventListener('click', () => this.downloadCourseware());
    },
    
    selectCourseware(element, filename, title) {
        document.querySelectorAll('.courseware-item').forEach(item => {
            item.classList.remove('active');
        });
        
        element.classList.add('active');
        
        this.openCourseware(filename, title);
    },
    
    downloadCourseware() {
        if (this.currentFilename) {
            const pdfPath = `courseware/${this.currentFilename}`;
            const link = document.createElement('a');
            link.href = pdfPath;
            link.download = this.currentFilename;
            link.click();
        }
    },
    
    async openCourseware(filename, title) {
        const viewer = document.getElementById('coursewareViewer');
        const titleElement = document.getElementById('currentCoursewareTitle');
        const pdfContainer = document.getElementById('pdfContainer');
        const downloadBtn = document.getElementById('downloadCourseware');
        
        this.currentFilename = filename;
        
        titleElement.textContent = title;
        
        if (downloadBtn) {
            downloadBtn.style.display = 'flex';
        }
        
        pdfContainer.innerHTML = '<div class="loading" style="text-align: center; padding: 40px; color: var(--text-tertiary);">📄 正在加载PDF...</div>';
        
        viewer.style.display = 'block';
        
        viewer.scrollIntoView({ behavior: 'smooth', block: 'start' });
        
        try {
            const pdfPath = `courseware/${filename}`;
            pdfContainer.innerHTML = `
                <div style="width: 100%; height: 750px; border-radius: 8px; overflow: hidden; box-shadow: var(--shadow-md);">
                    <iframe src="${pdfPath}" width="100%" height="100%" style="border: none;"></iframe>
                </div>
            `;
        } catch (error) {
            console.error('加载PDF失败:', error);
            pdfContainer.innerHTML = `
                <div style="text-align: center; padding: 40px; color: var(--text-tertiary);">
                    <p>❌ 无法加载PDF文件</p>
                    <p style="font-size: 14px; margin-top: 10px;">请尝试下载后查看</p>
                </div>
            `;
        }
    },
    
    closeViewer() {
        document.getElementById('coursewareViewer').style.display = 'none';
        document.getElementById('pdfContainer').innerHTML = '';
        document.getElementById('currentCoursewareTitle').textContent = '请选择课件查看';
        
        const downloadBtn = document.getElementById('downloadCourseware');
        if (downloadBtn) {
            downloadBtn.style.display = 'none';
        }
        
        document.querySelectorAll('.courseware-item').forEach(item => {
            item.classList.remove('active');
        });
        
        this.currentFilename = '';
    }
};
