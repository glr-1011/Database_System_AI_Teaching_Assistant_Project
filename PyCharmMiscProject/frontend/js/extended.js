// 扩展功能模块

// 解码Unicode转义序列
function decodeUnicode(str) {
    if (!str) return str;
    try {
        // 使用JSON解析来解码Unicode转义序列
        return JSON.parse('"' + str.replace(/\\u/g, '\\u').replace(/"/g, '\\"') + '"');
    } catch (e) {
        // 如果解析失败，返回原始字符串
        return str;
    }
}

// 简单的markdown转HTML函数
function markdownToHtml(markdown) {
    if (!markdown) return '';

    if (typeof marked === 'function') {
        return marked(markdown);
    }

    let html = markdown;

    // 转义HTML特殊字符（防止XSS）
    html = html.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

    // 粗体和斜体
    html = html.replace(/\*\*(.*?)\*\*/g, '<strong style="font-weight: 600;">$1</strong>');
    html = html.replace(/\*(.*?)\*/g, '<em style="font-style: italic;">$1</em>');

    // 代码块（带语法高亮样式）
    html = html.replace(/```(\w+)?\n([\s\S]*?)```/g, '<pre style="background: #1e1e1e; color: #d4d4d4; padding: 12px; border-radius: 8px; overflow-x: auto; font-family: monospace; font-size: 13px; margin: 12px 0;"><code>$2</code></pre>');
    html = html.replace(/`([^`]+)`/g, '<code style="background: #f0f0f0; padding: 2px 6px; border-radius: 4px; font-family: monospace; font-size: 13px;">$1</code>');

    // 标题（按优先级从高到低替换，避免冲突）
    html = html.replace(/^# (.*$)/gim, '<h1 style="margin: 24px 0 12px; font-size: 20px; font-weight: 600;">$1</h1>');
    html = html.replace(/^## (.*$)/gim, '<h2 style="margin: 20px 0 10px; font-size: 18px; font-weight: 600;">$1</h2>');
    html = html.replace(/^### (.*$)/gim, '<h3 style="margin: 16px 0 8px; font-size: 16px; font-weight: 600;">$1</h3>');
    html = html.replace(/^#### (.*$)/gim, '<h4 style="margin: 12px 0 6px; font-size: 14px; font-weight: 600;">$1</h4>');

    // 引用
    html = html.replace(/^> (.*$)/gim, '<blockquote style="border-left: 4px solid var(--primary-color); padding-left: 12px; margin: 12px 0; color: #666;">$1</blockquote>');

    // 无序列表
    html = html.replace(/^- (.*$)/gim, '<li style="margin-left: 20px; margin-bottom: 4px;">$1</li>');
    html = html.replace(/(<li[^>]*>.*?<\/li>)(\s*<li[^>]*>.*?<\/li>)+/g, '<ul style="margin: 8px 0;">$&</ul>');

    // 有序列表
    html = html.replace(/^(\d+)\. (.*$)/gim, '<li style="margin-left: 20px; margin-bottom: 4px;">$2</li>');

    // 换行
    html = html.replace(/\n/g, '<br>');

    return html;
}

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
        document.getElementById('analyzeQuestion')?.addEventListener('click', () => this.analyzeQuestion());
        document.getElementById('submitAnswer')?.addEventListener('click', () => this.submitAnswer());
        document.getElementById('favoriteQuestion')?.addEventListener('click', () => this.favoriteCurrentQuestion());
        
        document.querySelectorAll('.modal-close').forEach(btn => {
            btn.addEventListener('click', () => this.closeModal());
        });
    },
    
    async analyzeQuestion() {
        const questionInput = document.getElementById('practiceQuestionInput');
        const questionText = questionInput.value.trim();
        
        if (!questionText) {
            alert('请输入题目内容');
            return;
        }
        
        const listContainer = document.getElementById('questionList');
        listContainer.innerHTML = '<div class="loading">分析中...</div>';
        
        try {
            const response = await fetch(`${API_BASE_URL}/question-item/analyze`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    question: questionText
                })
            });
            
            if (!response.ok) throw new Error('分析失败');
            
            const data = await response.json();
            
            const analyzedQuestion = {
                id: Date.now(),
                question: questionText,
                question_type: data.question_type || 'fill',
                chapter: data.chapter || 1,
                answer: data.answer || '',
                options: data.options || null
            };
            
            // 保存到数据库（创建题目记录）
            try {
                await fetch(`${API_BASE_URL}/question-item`, {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({
                        student_id: 'guest',
                        question: questionText,
                        question_type: analyzedQuestion.question_type,
                        answer: analyzedQuestion.answer,
                        chapter: analyzedQuestion.chapter
                    })
                });
            } catch (e) {
                console.error('保存题目失败:', e);
            }
            
            // 恢复listContainer的内容（保持为空）
            listContainer.innerHTML = '';
            
            this.showQuestionModal(analyzedQuestion);
            
        } catch (error) {
            console.error('分析题目失败:', error);
            listContainer.innerHTML = '<p style="text-align: center; color: #999; padding: 24px;">分析失败，请重试</p>';
        }
    },
    
    showQuestionModal(question) {
        this.currentQuestion = question;
        const modal = document.getElementById('questionModal');
        const modalBody = document.getElementById('modalBody');
        
        let content = `
            <div class="question-content">
                <h4>题目</h4>
                <p>${question.question}</p>
            </div>
        `;
        
        if (question.question_type === 'choice') {
            const options = question.options || ['选项A', '选项B', '选项C', '选项D'];
            content += `
                <div class="question-content">
                    <h4>选项</h4>
                    <div class="question-options">
                        ${options.map((opt, idx) => `
                            <div class="option-item" data-option="${String.fromCharCode(65 + idx)}">
                                ${String.fromCharCode(65 + idx)}. ${opt}
                            </div>
                        `).join('')}
                    </div>
                </div>
            `;
        } else if (question.question_type === 'fill') {
            // 填空题：根据下划线数量生成对应数量的文本框
            const blankCount = (question.question.match(/_{2,}/g) || []).length || 1;
            content += `
                <div class="question-content">
                    <h4>你的答案</h4>
                    <div class="fill-blank-container">
                        ${Array.from({length: blankCount}, (_, i) => `
                            <div class="fill-blank-item">
                                <label>填空${i + 1}：</label>
                                <input type="text" class="fill-blank-input" id="fillAnswer${i}" placeholder="请输入第${i + 1}个空的答案...">
                            </div>
                        `).join('')}
                    </div>
                </div>
            `;
        } else if (question.question_type === 'judge') {
            // 判断题：显示正确/错误选项
            content += `
                <div class="question-content">
                    <h4>请判断</h4>
                    <div class="judge-options">
                        <div class="judge-item judge-true" data-value="true">
                            ✓ 正确
                        </div>
                        <div class="judge-item judge-false" data-value="false">
                            ✗ 错误
                        </div>
                    </div>
                </div>
            `;
        } else if (question.question_type === 'sql') {
            content += `
                <div class="question-content">
                    <h4>你的答案</h4>
                    <textarea class="answer-input" id="userAnswer" rows="6" placeholder="请输入SQL语句..."></textarea>
                </div>
            `;
        } else {
            // 其他题型或问答题，显示简答文本框
            content += `
                <div class="question-content">
                    <h4>你的答案</h4>
                    <textarea class="answer-input" id="userAnswer" rows="6" placeholder="请输入你的回答..."></textarea>
                </div>
            `;
        }
        
        modalBody.innerHTML = content;
        
        // 绑定选择题选项点击事件
        document.querySelectorAll('.option-item').forEach(item => {
            item.addEventListener('click', function() {
                document.querySelectorAll('.option-item').forEach(i => i.classList.remove('selected'));
                this.classList.add('selected');
            });
        });
        
        // 绑定判断题选项点击事件
        document.querySelectorAll('.judge-item').forEach(item => {
            item.addEventListener('click', function() {
                document.querySelectorAll('.judge-item').forEach(i => i.classList.remove('selected'));
                this.classList.add('selected');
            });
        });
        
        modal.classList.add('active');
    },
    
    closeModal() {
        document.getElementById('questionModal').classList.remove('active');
        this.currentQuestion = null;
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
        } else if (this.currentQuestion.question_type === 'fill') {
            // 填空题：收集所有填空的答案（使用逗号分隔）
            const fillInputs = document.querySelectorAll('.fill-blank-input');
            const answers = [];
            let hasEmpty = false;
            
            fillInputs.forEach((input, idx) => {
                const value = input.value.trim();
                if (!value) {
                    hasEmpty = true;
                }
                answers.push(value);
            });
            
            if (hasEmpty) {
                alert('请填写所有空格');
                return;
            }
            userAnswer = answers.join(',');
        } else if (this.currentQuestion.question_type === 'judge') {
            // 判断题：获取选中的选项
            const selected = document.querySelector('.judge-item.selected');
            if (!selected) {
                alert('请选择正确或错误');
                return;
            }
            userAnswer = selected.dataset.value;
        } else {
            userAnswer = document.getElementById('userAnswer')?.value;
            if (!userAnswer || !userAnswer.trim()) {
                alert('请输入答案');
                return;
            }
        }
        
        // 调用后端API提交答案并获取评估结果
        const submitBtn = document.getElementById('submitAnswer');
        submitBtn.disabled = true;
        submitBtn.textContent = '提交中...';
        
        try {
            const requestData = {
                question: this.currentQuestion.question,
                question_type: this.currentQuestion.question_type,
                user_answer: userAnswer,
                options: this.currentQuestion.options,
                reference_answer: this.currentQuestion.answer || '',
                student_id: state.studentId || 'guest'
            };
            
            console.log('【调试】提交答案请求数据:', requestData);
            console.log('【调试】API_BASE_URL:', API_BASE_URL);
            console.log('【调试】请求URL:', `${API_BASE_URL}/question-item/submit`);
            
            const response = await fetch(`${API_BASE_URL}/question-item/submit`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(requestData)
            });
            
            console.log('【调试】响应状态:', response.status);
            
            if (!response.ok) {
                const errorText = await response.text();
                console.error('提交答案失败:', errorText);
                throw new Error(`HTTP error! status: ${response.status}`);
            }
            
            const result = await response.json();
            console.log('【调试】提交答案响应数据:', result);
            
            // 显示答案和评估结果
            const modalBody = document.getElementById('modalBody');
            const answerSection = document.createElement('div');
            answerSection.className = 'question-content';
            
            let answerContent = result.answer || this.currentQuestion.answer || '暂无参考答案';
            let displayUserAnswer = userAnswer;
            
            // 根据题型处理显示内容
            if (this.currentQuestion.question_type === 'choice') {
                const options = this.currentQuestion.options || [];
                // 用户答案：现在是字母(A,B,C,D)，需要转换为索引
                const userAnswerLetter = userAnswer.toUpperCase();
                const userIdx = userAnswerLetter.charCodeAt(0) - 65; // A->0, B->1, etc.
                if (!Number.isNaN(userIdx) && userIdx >= 0 && userIdx < options.length) {
                    displayUserAnswer = `${userAnswerLetter}. ${options[userIdx]}`;
                } else {
                    displayUserAnswer = userAnswer;
                }
                // 选择题显示选项文本作为正确答案
                if (result.correct_answer && options.length > 0) {
                    const correctIdx = options.indexOf(result.correct_answer);
                    if (correctIdx >= 0) {
                        answerContent = `${String.fromCharCode(65 + correctIdx)}. ${result.correct_answer}`;
                    } else {
                        // 如果在options中找不到正确答案，直接显示
                        answerContent = result.correct_answer;
                    }
                } else if (result.answer) {
                    // 使用后端返回的完整参考答案
                    answerContent = result.answer;
                }
            } else if (this.currentQuestion.question_type === 'fill') {
                // 填空题显示解析后的答案数组
                if (result.correct_answer) {
                    try {
                        let correctAnswers = [];
                        // 先尝试解析为JSON数组
                        try {
                            correctAnswers = JSON.parse(result.correct_answer);
                        } catch {
                            // 如果不是JSON格式，尝试按逗号分割
                            correctAnswers = result.correct_answer.split(',');
                        }
                        answerContent = correctAnswers.map((ans, i) => `填空${i + 1}：${ans}`).join('<br>');
                    } catch (e) {
                        console.error('解析填空题答案失败:', e);
                    }
                }
            } else if (this.currentQuestion.question_type === 'judge') {
                // 判断题显示中文答案
                if (result.correct_text) {
                    answerContent = result.correct_text;
                }
            }
            
            // 解析LLM返回的JSON格式答案
            let llmAnalysis = '';
            if (result.answer) {
                try {
                    const answerJson = JSON.parse(result.answer);
                    if (answerJson.evaluation) {
                        llmAnalysis = answerJson.evaluation;
                    }
                } catch (e) {
                    // 如果不是JSON格式，直接使用answer作为解析内容
                    llmAnalysis = result.answer;
                }
            }
            
            // 如果没有解析内容，使用evaluation字段
            if (!llmAnalysis && result.evaluation) {
                llmAnalysis = result.evaluation;
            }
            
            // 解码correct_answer中的Unicode转义序列
            let decodedCorrectAnswer = result.correct_answer || '暂无';
            if (result.correct_answer) {
                try {
                    decodedCorrectAnswer = decodeUnicode(result.correct_answer);
                } catch (e) {
                    console.error('解码正确答案失败:', e);
                }
            }
            
            let resultHtml = `
                <h4>你的答案</h4>
                <div style="padding: 12px; background: ${result.is_correct ? '#e8f5e9' : '#ffebee'}; border-radius: var(--radius-sm); margin-bottom: 16px;">
                    ${displayUserAnswer}
                    <span style="float: right; font-weight: bold;">${result.is_correct ? '✓ 正确' : '✗ 错误'}</span>
                </div>
                <h4>正确答案</h4>
                <div style="padding: 12px; background: #e3f2fd; border-radius: var(--radius-sm); margin-bottom: 16px;">
                    ${decodedCorrectAnswer}
                </div>
                <h4>详细解析</h4>
                <div style="padding: 12px; background: var(--bg-tertiary); border-radius: var(--radius-sm);">
                    ${markdownToHtml(llmAnalysis) || '暂无解析'}
                </div>
            `;
            
            answerSection.innerHTML = resultHtml;
            modalBody.appendChild(answerSection);
            
            // 根据题型标记正确答案
            if (this.currentQuestion.question_type === 'choice') {
                const options = this.currentQuestion.options || [];
                let correctIndex = -1;
                
                // 尝试从后端返回的结果中获取正确答案
                if (result.correct_answer) {
                    correctIndex = options.indexOf(result.correct_answer);
                }
                
                // 如果没找到，尝试从参考答案中提取选项字母
                if (correctIndex === -1 && result.answer) {
                    const letterMatch = result.answer.match(/[ABCD]/);
                    if (letterMatch) {
                        const letter = letterMatch[0].toUpperCase();
                        correctIndex = letter.charCodeAt(0) - 65;
                    }
                }
                
                // 如果没找到，尝试使用原来的correct_option
                if (correctIndex === -1 && this.currentQuestion.correct_option !== undefined) {
                    correctIndex = this.currentQuestion.correct_option;
                }
                
                document.querySelectorAll('.option-item').forEach((item, idx) => {
                    // 标记正确答案
                    if (idx === correctIndex) {
                        item.classList.add('correct');
                    }
                    // 标记用户选择
                    if (item.classList.contains('selected')) {
                        // 如果用户选择的是正确答案，不标记为incorrect
                        if (idx !== correctIndex) {
                            item.classList.add('incorrect');
                        }
                    }
                });
            } else if (this.currentQuestion.question_type === 'fill') {
                // 填空题：标记每个填空的答案正确性
                const fillInputs = document.querySelectorAll('.fill-blank-input');
                let correctAnswers = [];
                if (result.correct_answer) {
                    // 先尝试解析为JSON数组
                    try {
                        correctAnswers = JSON.parse(result.correct_answer);
                    } catch {
                        // 如果不是JSON格式，尝试按逗号分割
                        correctAnswers = result.correct_answer.split(',');
                    }
                }
                
                // 解码每个正确答案中的Unicode转义序列
                correctAnswers = correctAnswers.map(ans => decodeUnicode(ans));
                
                fillInputs.forEach((input, idx) => {
                    if (correctAnswers[idx]) {
                        const userVal = input.value.trim();
                        const correctVal = correctAnswers[idx].trim();
                        if (userVal.toLowerCase() === correctVal.toLowerCase()) {
                            input.classList.add('correct');
                        } else {
                            input.classList.add('incorrect');
                            input.value += ` (正确答案: ${correctAnswers[idx]})`;
                        }
                    }
                });
            } else if (this.currentQuestion.question_type === 'judge') {
                // 判断题：标记正确/错误选项
                const correctAnswer = result.correct_answer === 'true';
                
                document.querySelectorAll('.judge-item').forEach((item) => {
                    const itemValue = item.dataset.value === 'true';
                    if (itemValue === correctAnswer) {
                        item.classList.add('correct');
                    } else if (item.classList.contains('selected')) {
                        item.classList.add('incorrect');
                    }
                });
            }
            
        } catch (error) {
            console.error('提交答案失败:', error);
            // 如果API调用失败，显示本地存储的答案
            const modalBody = document.getElementById('modalBody');
            const answerSection = document.createElement('div');
            answerSection.className = 'question-content';
            answerSection.innerHTML = `
                <h4>参考答案</h4>
                <div style="padding: 12px; background: var(--bg-tertiary); border-radius: var(--radius-sm);">
                    ${this.currentQuestion.answer || '暂无参考答案'}
                </div>
            `;
            modalBody.appendChild(answerSection);
        } finally {
            submitBtn.disabled = false;
            submitBtn.textContent = '提交答案';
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
    }
};

// SQL编辑器功能
const SQLEditorModule = {
    questions: [],
    currentQuestion: null,
    
    init: async function() {
        document.getElementById('evaluateSQL')?.addEventListener('click', () => this.evaluateSQL());
        document.getElementById('clearSQL')?.addEventListener('click', () => this.clearSQL());
        document.getElementById('exerciseSelect')?.addEventListener('change', (e) => this.handleQuestionSelect(e.target.value));
        
        await this.loadQuestions();
    },
    
    async loadQuestions() {
        try {
            const response = await fetch('./data/sql_exercises.json');
            this.questions = await response.json();
            
            this.populateQuestionSelect();
        } catch (error) {
            console.error('加载题目数据失败:', error);
            alert('加载题目数据失败，请检查网络或文件是否存在');
        }
    },
    
    populateQuestionSelect() {
        const select = document.getElementById('exerciseSelect');
        if (!select) return;
        
        const chapters = {};
        this.questions.forEach(q => {
            const chapter = q.chapter || '未分类';
            if (!chapters[chapter]) {
                chapters[chapter] = [];
            }
            chapters[chapter].push(q);
        });
        
        select.innerHTML = '<option value="">请选择练习题...</option>';
        
        Object.keys(chapters).sort().forEach(chapter => {
            const groupOption = document.createElement('option');
            groupOption.value = '';
            groupOption.disabled = true;
            groupOption.innerHTML = `--- ${chapter} ---`;
            select.appendChild(groupOption);
            
            chapters[chapter].forEach(q => {
                const option = document.createElement('option');
                option.value = q.global_id;
                option.innerHTML = `第${q.id}题: ${q.question.slice(0, 30)}...`;
                select.appendChild(option);
            });
        });
    },
    
    handleQuestionSelect(globalId) {
        if (!globalId) {
            this.currentQuestion = null;
            document.getElementById('sqlProblemDesc').innerHTML = '<p>请从下方选择一道练习题</p>';
            document.getElementById('tableStructure').style.display = 'none';
            return;
        }
        
        this.currentQuestion = this.questions.find(q => q.global_id == globalId);
        
        if (this.currentQuestion) {
            this.showQuestion();
        }
    },
    
    showQuestion() {
        if (!this.currentQuestion) return;
        
        const descDiv = document.getElementById('sqlProblemDesc');
        const structureDiv = document.getElementById('tableStructure');
        const fieldsDiv = document.getElementById('tableFields');
        
        descDiv.innerHTML = `
            <div style="margin-bottom: 12px;">
                <span style="display: inline-block; padding: 4px 8px; background: var(--primary-color); color: white; border-radius: 4px; font-size: 12px; margin-right: 8px;">
                    ${this.currentQuestion.chapter}
                </span>
                <span style="font-size: 14px; color: var(--text-secondary);">
                    第${this.currentQuestion.id}题
                </span>
            </div>
            <h4 style="margin-bottom: 8px;">题目</h4>
            <p style="line-height: 1.6;">${this.currentQuestion.question}</p>
        `;
        
        const tables = this.currentQuestion.table || {};
        const tableNames = Object.keys(tables);
        
        if (tableNames.length > 0) {
            let tableHtml = '';
            tableNames.forEach(tableName => {
                const table = tables[tableName];
                tableHtml += `
                    <div style="margin-bottom: 16px;">
                        <h5 style="margin-bottom: 8px;">${tableName} - ${table.description}</h5>
                        <table class="table-structure-table" style="font-size: 12px;">
                            <thead>
                                <tr>
                                    <th>字段名</th>
                                    <th>类型</th>
                                    <th>说明</th>
                                </tr>
                            </thead>
                            <tbody>
                                ${table.fields.map(field => `
                                    <tr>
                                        <td><code>${field.name}</code></td>
                                        <td>${field.type}</td>
                                        <td>${field.comment || '-'}</td>
                                    </tr>
                                `).join('')}
                            </tbody>
                        </table>
                    </div>
                `;
            });
            
            fieldsDiv.innerHTML = tableHtml;
            structureDiv.style.display = 'block';
        } else {
            structureDiv.style.display = 'none';
        }
        
        this.clearSQL();
    },
    
    runSQL: function() {
        // 已移除SQL执行功能
    },
    
    async evaluateSQL() {
        const sql = document.getElementById('sqlEditor').value.trim();
        if (!sql) {
            alert('请输入SQL语句');
            return;
        }
        
        if (!this.currentQuestion) {
            alert('请先选择一道练习题');
            return;
        }
        
        const resultDiv = document.getElementById('sqlResult');
        resultDiv.innerHTML = '<div class="loading">评估中...</div>';
        
        try {
            const response = await fetch(`${API_BASE_URL}/question/sql/evaluate`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    student_id: state.studentId || 'guest',
                    question: this.currentQuestion.question,
                    student_sql: sql,
                    table_schema: this.currentQuestion.table,
                    expected_answer: this.currentQuestion.answer,
                    session_id: 'default'
                })
            });
            
            if (!response.ok) {
                throw new Error('SQL评估失败');
            }
            
            const responseData = await response.json();
            const data = responseData.data || {};
            
            const score = Math.round((data.score || 0) * 100);
            
            let resultHtml = `
                <div class="sql-evaluation">
                    <div class="evaluation-score">评分: ${score}/100</div>
                    <div class="evaluation-feedback">
            `;
            
            if (score >= 80) {
                resultHtml += `<div style="color: var(--success-color); margin-bottom: 12px; font-weight: 600;">✓ 答案正确！</div>`;
            } else if (score >= 50) {
                resultHtml += `<div style="color: var(--warning-color); margin-bottom: 12px; font-weight: 600;">~ 部分正确，继续努力！</div>`;
            }
            
            // 使用markdownToHtml渲染评估结果中的Markdown文本
            if (data.evaluation) {
                resultHtml += `<div style="margin-top: 8px;">${markdownToHtml(data.evaluation)}</div>`;
            }
            
            resultHtml += `
                    </div>
                </div>
            `;
            
            resultDiv.innerHTML = resultHtml;
        } catch (error) {
            console.error('SQL评估失败:', error);
            resultDiv.innerHTML = `
                <div style="color: var(--error-color); margin-bottom: 12px;">
                    评估失败: ${error.message}
                </div>
                <div style="padding: 12px; background: var(--bg-tertiary); border-radius: var(--radius-sm);">
                    <p>请检查网络连接或后端服务是否正常运行</p>
                    <p style="margin-top: 8px; font-size: 12px; color: var(--text-secondary);">评估接口: ${API_BASE_URL}/question/sql/evaluate</p>
                </div>
            `;
        }
    },
    
    clearSQL() {
        document.getElementById('sqlEditor').value = '';
        document.getElementById('sqlResult').innerHTML = `
            <div class="empty-state">
                <span class="empty-icon">📝</span>
                <p>选择题目后编写SQL，点击"评估"获取反馈</p>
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
        try {
            // 加载学生知识点掌握情况
            const masteryData = await this.getStudentMastery();
            
            // 加载学习进度
            this.updateProgress(masteryData);
            
            // 加载推荐内容
            this.loadRecommendedTopics(masteryData);
            this.loadRecommendedQuestions(masteryData);
            this.loadLearningAdvice(masteryData);
        } catch (error) {
            console.error('加载推荐失败:', error);
            // 失败时使用默认数据
            this.updateProgress();
            this.loadRecommendedTopics();
            this.loadRecommendedQuestions();
            this.loadLearningAdvice();
        }
    },
    
    async getStudentMastery() {
        // 检查是否已登录
        if (typeof AuthModule !== 'undefined' && AuthModule.isLoggedIn()) {
            const user = AuthModule.getCurrentUser();
            try {
                const response = await fetch(`${API_BASE_URL}/students/${user.student_id}/mastery`);
                if (response.ok) {
                    return await response.json();
                }
            } catch (error) {
                console.error('获取知识点掌握情况失败:', error);
            }
        }
        // 返回默认数据
        return {
            overall_progress: 65,
            current_chapter: 3,
            mastery_level: 'intermediate',
            weak_areas: ['事务管理', '并发控制'],
            strong_areas: ['SQL基础查询', '数据模型'],
            recent_questions: []
        };
    },
    
    updateProgress(masteryData = null) {
        if (masteryData) {
            document.getElementById('learningProgress').textContent = masteryData.overall_progress + '%';
            document.getElementById('currentChapter').textContent = `第${masteryData.current_chapter}章`;
            
            const levelMap = {
                'beginner': '初级',
                'intermediate': '中级',
                'advanced': '高级'
            };
            document.getElementById('masteryLevel').textContent = levelMap[masteryData.mastery_level] || '中级';
        } else {
            // 模拟数据（实际应从后端获取）
            document.getElementById('learningProgress').textContent = '65%';
            document.getElementById('currentChapter').textContent = '第3章';
            document.getElementById('masteryLevel').textContent = '中级';
        }
    },
    
    loadRecommendedTopics(masteryData = null) {
        const container = document.getElementById('recommendedTopics');
        
        let topics = [];
        
        if (masteryData && masteryData.weak_areas) {
            // 基于薄弱环节生成推荐
            topics = masteryData.weak_areas.map(area => {
                const topicMap = {
                    '事务管理': {
                        title: '事务管理',
                        desc: '深入理解事务的ACID特性和隔离级别',
                        keyword: '事务管理'
                    },
                    '并发控制': {
                        title: '并发控制',
                        desc: '学习锁机制和并发调度算法',
                        keyword: '并发控制'
                    },
                    'SQL优化': {
                        title: 'SQL优化',
                        desc: '掌握SQL查询优化技巧和执行计划分析',
                        keyword: 'SQL优化'
                    },
                    '数据库设计': {
                        title: '数据库设计',
                        desc: '学习实体关系模型和规范化理论',
                        keyword: '数据库设计'
                    }
                };
                return topicMap[area] || {
                    title: area,
                    desc: `加强${area}的学习`,
                    keyword: area
                };
            });
        } else {
            // 默认推荐
            topics = [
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
        }
        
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
    
    loadRecommendedQuestions(masteryData = null) {
        const container = document.getElementById('recommendedQuestions');
        
        let questions = [];
        
        if (masteryData && masteryData.weak_areas) {
            // 基于薄弱环节生成推荐题目
            questions = masteryData.weak_areas.map(area => {
                const questionMap = {
                    '事务管理': {
                        title: '事务ACID特性练习',
                        desc: '巩固事务的原子性、一致性、隔离性和持久性'
                    },
                    '并发控制': {
                        title: '并发调度练习',
                        desc: '学习如何处理并发操作中的冲突'
                    },
                    'SQL优化': {
                        title: 'SQL查询优化练习',
                        desc: '学习如何优化复杂查询的性能'
                    },
                    '数据库设计': {
                        title: '数据库设计练习',
                        desc: '练习实体关系建模和表结构设计'
                    }
                };
                return questionMap[area] || {
                    title: `${area}练习`,
                    desc: `加强${area}相关的练习`
                };
            });
        } else {
            // 默认推荐
            questions = [
                {
                    title: 'SQL JOIN查询练习',
                    desc: '巩固多表连接查询的知识点'
                },
                {
                    title: '索引优化练习',
                    desc: '学习如何创建和使用索引提升查询性能'
                }
            ];
        }
        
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
    
    loadLearningAdvice(masteryData = null) {
        const container = document.getElementById('learningAdvice');
        
        let advice = [];
        
        if (masteryData) {
            // 基于学生情况生成个性化建议
            if (masteryData.strong_areas && masteryData.strong_areas.length > 0) {
                masteryData.strong_areas.forEach(area => {
                    advice.push({ text: `你在${area}方面表现优秀，继续保持！` });
                });
            }
            
            if (masteryData.weak_areas && masteryData.weak_areas.length > 0) {
                masteryData.weak_areas.forEach(area => {
                    advice.push({ text: `建议加强${area}的学习` });
                });
            }
            
            // 添加通用建议
            advice.push({ text: '多做SQL优化相关的练习题' });
            advice.push({ text: '尝试完成一个完整的数据库设计项目' });
        } else {
            // 默认建议
            advice = [
                { text: '你在SQL基础查询方面表现优秀，继续保持！' },
                { text: '建议加强事务和并发控制的学习' },
                { text: '多做SQL优化相关的练习题' },
                { text: '尝试完成一个完整的数据库设计项目' }
            ];
        }
        
        container.innerHTML = advice.map(item => `
            <div class="advice-item">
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
        // 移除其他项的active状态
        document.querySelectorAll('.courseware-item').forEach(item => {
            item.classList.remove('active');
        });
        
        // 添加当前项的active状态
        element.classList.add('active');
        
        // 打开课件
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
        
        // 保存当前文件名
        this.currentFilename = filename;
        
        // 在页面标题下方显示PDF标题
        titleElement.textContent = title;
        
        // 显示下载按钮
        if (downloadBtn) {
            downloadBtn.style.display = 'flex';
        }
        
        pdfContainer.innerHTML = '<div class="loading" style="text-align: center; padding: 40px; color: var(--text-tertiary);">📄 正在加载PDF...</div>';
        
        // 显示查看器
        viewer.style.display = 'block';
        
        // 滚动到查看器位置
        viewer.scrollIntoView({ behavior: 'smooth', block: 'start' });
        
        try {
            // 使用iframe直接嵌入PDF，这是最可靠的方式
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
        
        // 隐藏下载按钮
        const downloadBtn = document.getElementById('downloadCourseware');
        if (downloadBtn) {
            downloadBtn.style.display = 'none';
        }
        
        // 移除所有active状态
        document.querySelectorAll('.courseware-item').forEach(item => {
            item.classList.remove('active');
        });
        
        this.currentFilename = '';
    }
};

// 知识图谱数据（从API加载）
let knowledgeGraphData = null;

// 知识图谱功能
const KnowledgeGraphModule = {
    initialized: false,
    refreshInterval: null,
    refreshIntervalTime: 30000, // 30秒自动刷新一次
    
    init: function() {
        // 无论是否已初始化，都重新加载数据
        // 确保页面切换时能正确显示知识图谱
        this.loadGraphData();
        this.startAutoRefresh();
    },
    
    startAutoRefresh() {
        // 清除现有的定时器
        this.stopAutoRefresh();
        
        // 设置新的定时器
        this.refreshInterval = setInterval(() => {
            // 只在图谱已初始化的情况下自动刷新
            if (this.initialized && knowledgeGraphData) {
                this.loadGraphData(true);
            }
        }, this.refreshIntervalTime);
        
        console.log(`知识图谱自动刷新已启动，每${this.refreshIntervalTime/1000}秒刷新一次`);
    },
    
    stopAutoRefresh() {
        if (this.refreshInterval) {
            clearInterval(this.refreshInterval);
            this.refreshInterval = null;
        }
    },
    
    async loadGraphData(isAutoRefresh = false) {
        const container = document.getElementById('graphContainer');
        
        // 检查容器是否存在
        if (!container) {
            console.warn('知识图谱容器不存在');
            return;
        }
        
        // 只在非自动刷新时显示加载动画
        if (!isAutoRefresh) {
            container.innerHTML = '<div class="loading"><p>正在加载知识图谱...</p></div>';
        }
        
        try {
            const response = await fetch(`${API_BASE_URL}/knowledge/graph`);
            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }
            const data = await response.json();
            
            // 保存数据到全局变量
            knowledgeGraphData = data;
            this.initialized = true;
            
            // 检查DOM元素是否已存在
            const graphElement = document.getElementById('knowledgeGraph');
            if (!graphElement) {
                // 创建DOM元素
                this.createGraphDOM(container);
                
                // 初始化图谱
                setTimeout(() => {
                    this.initGraph();
                    this.bindEvents();
                }, 300);
            } else {
                // 如果是页面切换重新进入，需要重新初始化图谱
                if (!isAutoRefresh) {
                    // 移除旧的图表实例
                    const chart = echarts.getInstanceByDom(graphElement);
                    if (chart) {
                        chart.dispose();
                    }
                    
                    // 重新创建DOM并初始化
                    container.innerHTML = '';
                    this.createGraphDOM(container);
                    
                    setTimeout(() => {
                        this.initGraph();
                        this.bindEvents();
                    }, 300);
                } else {
                    // 自动刷新时更新现有图谱
                    const chart = echarts.getInstanceByDom(graphElement);
                    if (chart) {
                        // 重新显示完整图谱
                        this.showAllNodes(chart);
                        
                        // 调整大小确保渲染正确
                        setTimeout(() => {
                            chart.resize();
                        }, 100);
                        
                        console.log('知识图谱已自动更新');
                    }
                }
            }
            
        } catch (error) {
            console.error('加载知识图谱失败:', error);
            
            // 只在非自动刷新时显示错误信息
            if (!isAutoRefresh) {
                container.innerHTML = `
                    <div class="error">
                        <p>知识图谱加载失败</p>
                        <p>${error.message}</p>
                        <button onclick="KnowledgeGraphModule.loadGraphData()" class="btn-small">重试</button>
                    </div>
                `;
            }
        }
    },
    
    createGraphDOM(container) {
        container.innerHTML = `
            <div style="width: 100%; display: flex; flex-direction: column; height: 100%; min-height: 450px;">
                <div style="margin-bottom: 15px; display: flex; gap: 10px; flex-wrap: wrap;">
                    <input type="text" id="searchInput" placeholder="搜索知识点..." style="flex: 1; min-width: 200px; padding: 8px; border: 1px solid #ddd; border-radius: 4px;">
                    <button id="searchBtn" class="btn-small">搜索</button>
                    <button id="backBtn" class="btn-small">返回完整图谱</button>
                    <button id="refreshBtn" class="btn-small">刷新</button>
                </div>
                <div style="display: flex; flex: 1; gap: 15px; min-height: 350px; overflow: hidden;">
                    <div id="knowledgeGraph" style="flex: 2; border: 1px solid #ddd; border-radius: 8px; position: relative; height: 100%; min-height: 350px; background: #fafafa;"></div>
                    <div id="nodeInfo" style="flex: 1; border: 1px solid #ddd; border-radius: 8px; padding: 15px; overflow-y: auto; min-width: 250px; background: #fff;">
                        <p style="color: #666;">点击节点查看详情，可拖拽节点调整位置</p>
                    </div>
                </div>
            </div>
        `;
    },
    
    initGraph() {
        if (!knowledgeGraphData || !knowledgeGraphData.nodes) {
            console.error('知识图谱数据未加载');
            return;
        }

        const graphElement = document.getElementById('knowledgeGraph');
        if (!graphElement) {
            console.error('knowledgeGraph element not found');
            return;
        }

        if (typeof echarts === 'undefined') {
            console.error('ECharts 未加载');
            return;
        }

        try {
            // 确保容器有明确的高度
            const containerHeight = graphElement.parentElement.clientHeight;
            graphElement.style.height = containerHeight + 'px';
            graphElement.style.minHeight = '350px';

            const myChart = echarts.init(graphElement, null, {
                renderer: 'canvas'
            });
            this.myChart = myChart;

            // 强制调整大小
            myChart.resize();

            this.showAllNodes(myChart);

            // 多次 resize 确保渲染正确
            setTimeout(() => {
                myChart.resize();
            }, 100);
            setTimeout(() => {
                myChart.resize();
            }, 500);

            myChart.on('click', (params) => {
                if (params.dataType === 'node') {
                    const nodeId = params.data.id;
                    this.showNodeDetails(nodeId);

                    const node = knowledgeGraphData.nodes.find(n => n.id === nodeId);
                    if (node && node.category < 2) {
                        this.showChildNodes(myChart, nodeId);
                    }
                }
            });

            window.addEventListener('resize', () => {
                if (myChart) {
                    myChart.resize();
                }
            });

            console.log('知识图谱初始化成功，节点数:', knowledgeGraphData.nodes.length);
            console.log('知识图谱数据:', knowledgeGraphData);
        } catch (error) {
            console.error('知识图谱初始化失败:', error);
            console.error('错误堆栈:', error.stack);
        }
    },
    
    showAllNodes(chart) {
        const nodes = knowledgeGraphData.nodes;
        const links = knowledgeGraphData.links;

        console.log('渲染知识图谱，节点数:', nodes.length, '连线数:', links.length);
        console.log('第一个节点:', nodes[0]);
        console.log('第一条连线:', links[0]);

        // 确保数据格式正确
        const validNodes = nodes.filter(n => n && n.id && n.name);
        const validLinks = links.filter(l => l && l.source && l.target);

        console.log('有效节点数:', validNodes.length, '有效连线数:', validLinks.length);

        const option = {
            title: {
                text: '完整知识图谱',
                left: 'center',
                top: 20,
                textStyle: {
                    fontSize: 18,
                    fontWeight: 'bold'
                }
            },
            tooltip: {
                trigger: 'item',
                formatter: (params) => {
                    if (params.dataType === 'node') {
                        return params.data.name;
                    } else {
                        return params.data.name;
                    }
                }
            },
            legend: {
                data: knowledgeGraphData.categories.map(c => c.name),
                right: 20,
                top: 60,
                orient: 'vertical'
            },
            series: [{
                type: 'graph',
                layout: 'force',
                data: validNodes,
                links: validLinks,
                categories: knowledgeGraphData.categories,
                roam: true,
                draggable: true,
                label: {
                    show: true,
                    position: 'right',
                    formatter: '{b}'
                },
                lineStyle: {
                    color: 'source',
                    curveness: 0.3
                },
                emphasis: {
                    focus: 'adjacency',
                    lineStyle: {
                        width: 4
                    }
                },
                force: {
                    repulsion: 2000,
                    edgeLength: [100, 200],
                    gravity: 0.1,
                    center: ['50%', '50%'],
                    layoutAnimation: true
                },
                left: '10%',
                right: '10%',
                top: '10%',
                bottom: '10%'
            }]
        };

        chart.setOption(option);
        document.getElementById('nodeInfo').innerHTML = '<p>点击节点查看详情，可拖拽节点调整位置</p>';
    },

    showLevelNodes(chart, level) {
        const nodes = knowledgeGraphData.nodes.filter(node => node.category === level);
        const links = [];

        const option = {
            title: {
                text: level === 0 ? '一级知识点' : level === 1 ? '二级知识点' : '三级知识点',
                left: 'center',
                top: 20,
                textStyle: {
                    fontSize: 18,
                    fontWeight: 'bold'
                }
            },
            tooltip: {
                trigger: 'item',
                formatter: (params) => {
                    if (params.dataType === 'node') {
                        return params.data.name;
                    } else {
                        return params.data.name;
                    }
                }
            },
            legend: {
                data: knowledgeGraphData.categories.map(c => c.name),
                right: 20,
                top: 60,
                orient: 'vertical'
            },
            series: [{
                type: 'graph',
                layout: 'force',
                data: nodes,
                links: links,
                categories: knowledgeGraphData.categories,
                roam: true,
                label: {
                    show: true,
                    position: 'right',
                    formatter: '{b}'
                },
                lineStyle: {
                    color: 'source',
                    curveness: 0.3
                },
                emphasis: {
                    focus: 'adjacency',
                    lineStyle: {
                        width: 4
                    }
                },
                force: {
                    repulsion: 1000,
                    edgeLength: [80, 120],
                    gravity: 0.1,
                    center: ['50%', '50%'],
                    layoutAnimation: true
                },
                left: '10%',
                right: '10%',
                top: '10%',
                bottom: '10%'
            }]
        };

        chart.setOption(option);
        document.getElementById('nodeInfo').innerHTML = '<p>点击节点查看详情</p>';
    },

    showChildNodes(chart, parentId) {
        const relatedLinks = knowledgeGraphData.links.filter(link => link.source === parentId);
        const childNodeIds = relatedLinks.map(link => link.target);
        
        const nodes = [
            knowledgeGraphData.nodes.find(n => n.id === parentId),
            ...childNodeIds.map(id => knowledgeGraphData.nodes.find(n => n.id === id))
        ].filter(n => n);
        
        const option = {
            title: {
                text: nodes[0] ? `知识点: ${nodes[0].name}` : '知识点',
                left: 'center',
                top: 40,
                textStyle: {
                    fontSize: 18,
                    fontWeight: 'bold'
                }
            },
            tooltip: {
                trigger: 'item',
                formatter: (params) => {
                    if (params.dataType === 'node') {
                        return params.data.name;
                    } else {
                        return params.data.name;
                    }
                }
            },
            legend: {
                data: knowledgeGraphData.categories.map(c => c.name),
                right: 30,
                bottom: 30,
                orient: 'vertical'
            },
            series: [{
                type: 'graph',
                layout: 'force',
                data: nodes,
                links: relatedLinks,
                categories: knowledgeGraphData.categories,
                roam: true,
                label: {
                    show: true,
                    position: 'right',
                    formatter: '{b}'
                },
                lineStyle: {
                    color: 'source',
                    curveness: 0.3
                },
                emphasis: {
                    focus: 'adjacency',
                    lineStyle: {
                        width: 4
                    }
                },
                force: {
                    repulsion: 1000,
                    edgeLength: [80, 120],
                    gravity: 0.1,
                    center: ['50%', '50%'],
                    layoutAnimation: true
                },
                left: '10%',
                right: '10%',
                top: '10%',
                bottom: '10%'
            }]
        };

        chart.setOption(option);
    },

    showNodeDetails(nodeId) {
        // 从知识图谱数据中获取节点信息
        const node = knowledgeGraphData.nodes.find(n => n.id === nodeId);
        if (!node) return;
        
        // 获取节点的关系
        const relatedLinks = knowledgeGraphData.links.filter(link => link.source === nodeId || link.target === nodeId);
        
        let html = `<h4>${node.name}</h4>`;
        html += `<p>分类: ${knowledgeGraphData.categories[node.category]?.name || '未知'}</p>`;
        
        if (relatedLinks.length > 0) {
            html += `<div style="margin-top: 15px;"><strong>关联关系:</strong>`;
            relatedLinks.forEach(link => {
                if (link.source === nodeId) {
                    const targetNode = knowledgeGraphData.nodes.find(n => n.id === link.target);
                    html += `<div style="margin-top: 5px;">${link.name}: ${targetNode ? targetNode.name : link.target}</div>`;
                } else {
                    const sourceNode = knowledgeGraphData.nodes.find(n => n.id === link.source);
                    html += `<div style="margin-top: 5px;">被${sourceNode ? sourceNode.name : link.source}${link.name}</div>`;
                }
            });
            html += '</div>';
        }
        
        html += `<div style="margin-top: 15px;">
            <button onclick="askAboutKnowledge('${node.name}')" class="btn-small">
                💡 提问关于"${node.name}"的问题
            </button>
        </div>`;
        
        document.getElementById('nodeInfo').innerHTML = html;
    },
    
    bindEvents() {
        document.getElementById('backBtn').addEventListener('click', () => {
            const chart = echarts.getInstanceByDom(document.getElementById('knowledgeGraph'));
            if (chart) {
                this.showAllNodes(chart);
            }
        });
        
        document.getElementById('refreshBtn').addEventListener('click', () => {
            this.loadGraphData();
        });
        
        document.getElementById('searchBtn').addEventListener('click', () => this.searchNode());
        
        document.getElementById('searchInput').addEventListener('keypress', (e) => {
            if (e.key === 'Enter') {
                this.searchNode();
            }
        });
    },
    
    searchNode() {
        const searchText = document.getElementById('searchInput').value.trim();
        if (!searchText) return;
        
        const matchedNode = knowledgeGraphData.nodes.find(node => 
            node.name.toLowerCase().includes(searchText.toLowerCase())
        );
        
        if (matchedNode) {
            this.showNodeDetails(matchedNode.id);
            
            const chart = echarts.getInstanceByDom(document.getElementById('knowledgeGraph'));
            if (chart) {
                const parentLink = knowledgeGraphData.links.find(link => link.target === matchedNode.id);
                if (parentLink) {
                    this.showChildNodes(chart, parentLink.source);
                } else {
                    this.showLevelNodes(chart, matchedNode.category);
                }
            }
        } else {
            alert('未找到匹配的知识点');
        }
    }
};

// 全局函数
window.askAboutKnowledge = function(knowledgeName) {
    const question = `请解释一下"${knowledgeName}"是什么？`;
    
    // 切换到聊天页面并填充问题
    switchPage('chat');
    const questionInput = document.getElementById('questionInput');
    if (questionInput) {
        questionInput.value = question;
        // 自动点击发送按钮
        setTimeout(() => {
            document.getElementById('sendBtn').click();
        }, 500);
    }
};

// 初始化扩展功能
document.addEventListener('DOMContentLoaded', () => {
    PracticeModule.init();
    SQLEditorModule.init();
    FavoritesModule.init();
    RecommendModule.init();
    CoursewareModule.init();
    KnowledgeGraphModule.init();
});

// 导出到全局
window.RecommendModule = RecommendModule;
window.CoursewareModule = CoursewareModule;
window.KnowledgeGraphModule = KnowledgeGraphModule;
