// API配置
const API_BASE_URL = 'http://localhost:8000/api';

// 全局状态
const state = {
    currentPage: 'chat',
    studentId: 'student_001',
    sessionId: 'session_001',
    questionHistory: []
};

// 初始化
document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initChatInput();
    initStudentInfo();
    loadInitialData();
});

// 导航功能
function initNavigation() {
    const navItems = document.querySelectorAll('.nav-item');
    navItems.forEach(item => {
        item.addEventListener('click', () => {
            const page = item.dataset.page;
            switchPage(page);
        });
    });
}

function switchPage(pageName) {
    // 更新导航状态
    document.querySelectorAll('.nav-item').forEach(item => {
        item.classList.toggle('active', item.dataset.page === pageName);
    });
    
    // 更新页面显示
    document.querySelectorAll('.page').forEach(page => {
        page.classList.toggle('active', page.id === `${pageName}-page`);
    });
    
    state.currentPage = pageName;
    
    // 加载页面数据
    loadPageData(pageName);
}

function loadPageData(pageName) {
    switch(pageName) {
        case 'history':
            loadHistory();
            break;
        case 'stats':
            loadStats();
            break;
    }
}

// 学生信息管理
function initStudentInfo() {
    // 如果已登录，使用登录用户的信息
    if (typeof AuthModule !== 'undefined' && AuthModule.isLoggedIn()) {
        const user = AuthModule.getCurrentUser();
        state.studentId = user.student_id;
        state.sessionId = `session_${Date.now()}`;
    } else {
        // 未登录使用默认值
        state.studentId = 'guest';
        state.sessionId = 'default';
    }
}

// 聊天输入功能
function initChatInput() {
    const input = document.getElementById('questionInput');
    const sendBtn = document.getElementById('sendBtn');
    
    // 自动调整输入框高度
    input.addEventListener('input', () => {
        input.style.height = 'auto';
        input.style.height = input.scrollHeight + 'px';
    });
    
    // 发送消息
    sendBtn.addEventListener('click', sendQuestion);
    
    // 回车发送（Shift+Enter换行）
    input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendQuestion();
        }
    });
}

// 发送问题
async function sendQuestion() {
    const input = document.getElementById('questionInput');
    const question = input.value.trim();
    
    if (!question) return;
    
    // 检查是否已登录
    if (typeof AuthModule !== 'undefined' && !AuthModule.isLoggedIn()) {
        alert('请先登录后再提问');
        AuthModule.showLoginModal();
        return;
    }
    
    const streamMode = document.getElementById('streamMode').checked;
    
    // 清空输入框
    input.value = '';
    input.style.height = 'auto';
    
    // 显示用户消息
    addMessage('user', question);
    
    // 禁用发送按钮
    const sendBtn = document.getElementById('sendBtn');
    sendBtn.disabled = true;
    
    try {
        if (streamMode) {
            await sendQuestionStream(question);
        } else {
            await sendQuestionNormal(question);
        }
    } catch (error) {
        console.error('发送问题失败:', error);
        addMessage('assistant', '抱歉，发送问题时出现错误。请检查网络连接或稍后重试。', null, true);
    } finally {
        sendBtn.disabled = false;
    }
}

// 普通模式发送问题
async function sendQuestionNormal(question) {
    // 显示加载状态
    const loadingId = addLoadingMessage();
    
    try {
        const response = await fetch(`${API_BASE_URL}/question`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                student_id: state.studentId,
                question: question,
                session_id: state.sessionId
            })
        });
        
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const result = await response.json();
        
        // 移除加载消息
        removeMessage(loadingId);
        
        // API返回的数据结构是 {code, message, data, timestamp}，需要访问data.data
        const data = result.data || result;
        
        // 显示回答
        addMessage('assistant', data.answer, data.sources);
        
        // 保存到历史
        state.questionHistory.unshift(data);
        
    } catch (error) {
        removeMessage(loadingId);
        throw error;
    }
}

// 流式模式发送问题
async function sendQuestionStream(question) {
    const messageId = addMessage('assistant', '', null);
    
    try {
        const response = await fetch(`${API_BASE_URL}/question/stream`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                student_id: state.studentId,
                question: question,
                session_id: state.sessionId
            })
        });
        
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        let fullAnswer = '';
        let sources = null;
        
        while (true) {
            const { done, value } = await reader.read();
            
            if (done) break;
            
            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop();
            
            for (const line of lines) {
                if (line.startsWith('data: ')) {
                    const data = line.slice(6);
                    
                    if (data === '[DONE]') {
                        continue;
                    }
                    
                    try {
                        const parsed = JSON.parse(data);
                        
                        if (parsed.type === 'content') {
                            fullAnswer += parsed.content;
                            updateMessage(messageId, fullAnswer, sources);
                        } else if (parsed.type === 'sources') {
                            sources = parsed.sources;
                            updateMessage(messageId, fullAnswer, sources);
                        }
                    } catch (e) {
                        console.error('解析SSE数据失败:', e);
                    }
                }
            }
        }
        
    } catch (error) {
        updateMessage(messageId, '抱歉，获取回答时出现错误。', null, true);
        throw error;
    }
}

// 添加消息到聊天界面
function addMessage(role, content, sources = null, isError = false) {
    const messagesContainer = document.getElementById('chatMessages');
    
    // 移除欢迎消息
    const welcomeMsg = messagesContainer.querySelector('.welcome-message');
    if (welcomeMsg) {
        welcomeMsg.remove();
    }
    
    const messageId = `msg-${Date.now()}-${Math.random()}`;
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${role}`;
    messageDiv.id = messageId;
    
    const avatar = role === 'user' ? '👤' : '🤖';
    
    let sourcesHtml = '';
    if (sources && sources.length > 0) {
        sourcesHtml = `
            <div class="message-sources">
                <h4>📚 参考来源：</h4>
                ${sources.map(source => `
                    <div class="source-item">
                        <div class="source-title">${source.source || '未知来源'}</div>
                        <div class="source-meta">
                            ${source.category ? `分类: ${source.category} | ` : ''}
                            ${source.chapter ? `章节: ${source.chapter} | ` : ''}
                            相关度: ${(source.relevance_score * 100).toFixed(0)}%
                        </div>
                    </div>
                `).join('')}
            </div>
        `;
    }
    
    // 添加收藏按钮（仅对AI回答）
    let favoriteBtn = '';
    if (role === 'assistant' && content) {
        favoriteBtn = `<button class="btn-favorite" onclick="favoriteQA('${messageId}')">⭐ 收藏</button>`;
    }
    
    messageDiv.innerHTML = `
        <div class="message-avatar">${avatar}</div>
        <div class="message-content">
            <div class="message-bubble ${isError ? 'error' : ''}">${formatMessage(content)}</div>
            ${sourcesHtml}
            <div class="message-meta">
                ${new Date().toLocaleTimeString('zh-CN')}
                ${favoriteBtn}
            </div>
        </div>
    `;
    
    messagesContainer.appendChild(messageDiv);
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
    
    return messageId;
}

// 添加加载消息
function addLoadingMessage() {
    const messagesContainer = document.getElementById('chatMessages');
    const messageId = `loading-${Date.now()}`;
    
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message assistant';
    messageDiv.id = messageId;
    
    messageDiv.innerHTML = `
        <div class="message-avatar">🤖</div>
        <div class="message-content">
            <div class="message-bubble">
                <div class="typing-indicator">
                    <div class="typing-dot"></div>
                    <div class="typing-dot"></div>
                    <div class="typing-dot"></div>
                </div>
            </div>
        </div>
    `;
    
    messagesContainer.appendChild(messageDiv);
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
    
    return messageId;
}

// 更新消息内容
function updateMessage(messageId, content, sources = null, isError = false) {
    const messageDiv = document.getElementById(messageId);
    if (!messageDiv) return;
    
    const bubble = messageDiv.querySelector('.message-bubble');
    if (bubble) {
        bubble.innerHTML = formatMessage(content);
        if (isError) {
            bubble.classList.add('error');
        }
    }
    
    // 更新来源
    if (sources && sources.length > 0) {
        let sourcesDiv = messageDiv.querySelector('.message-sources');
        if (!sourcesDiv) {
            sourcesDiv = document.createElement('div');
            sourcesDiv.className = 'message-sources';
            messageDiv.querySelector('.message-content').insertBefore(
                sourcesDiv,
                messageDiv.querySelector('.message-meta')
            );
        }
        
        sourcesDiv.innerHTML = `
            <h4>📚 参考来源：</h4>
            ${sources.map(source => `
                <div class="source-item">
                    <div class="source-title">${source.source || '未知来源'}</div>
                    <div class="source-meta">
                        ${source.category ? `分类: ${source.category} | ` : ''}
                        ${source.chapter ? `章节: ${source.chapter} | ` : ''}
                        相关度: ${(source.relevance_score * 100).toFixed(0)}%
                    </div>
                </div>
            `).join('')}
        `;
    }
    
    const messagesContainer = document.getElementById('chatMessages');
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

// 移除消息
function removeMessage(messageId) {
    const messageDiv = document.getElementById(messageId);
    if (messageDiv) {
        messageDiv.remove();
    }
}

// 格式化消息内容
function formatMessage(content) {
    if (!content) return '';
    
    // 转义HTML
    content = content.replace(/&/g, '&amp;')
                    .replace(/</g, '&lt;')
                    .replace(/>/g, '&gt;');
    
    // 转换换行
    content = content.replace(/\n/g, '<br>');
    
    // 转换代码块
    content = content.replace(/```(\w+)?\n([\s\S]*?)```/g, '<pre><code>$2</code></pre>');
    
    // 转换行内代码
    content = content.replace(/`([^`]+)`/g, '<code>$1</code>');
    
    return content;
}

// 加载历史记录
async function loadHistory() {
    const historyList = document.getElementById('historyList');
    
    if (state.questionHistory.length === 0) {
        historyList.innerHTML = `
            <div class="empty-state">
                <span class="empty-icon">📭</span>
                <p>暂无历史记录</p>
            </div>
        `;
        return;
    }
    
    historyList.innerHTML = state.questionHistory.map(item => `
        <div class="history-item" onclick="viewHistoryItem('${item.question_id}')">
            <div class="history-question">${item.question}</div>
            <div class="history-answer">${item.answer}</div>
            <div class="history-time">${new Date(item.timestamp).toLocaleString('zh-CN')}</div>
        </div>
    `).join('');
}

// 查看历史记录详情
function viewHistoryItem(questionId) {
    const item = state.questionHistory.find(q => q.question_id === questionId);
    if (!item) return;
    
    // 切换到聊天页面
    switchPage('chat');
    
    // 显示历史问答
    const messagesContainer = document.getElementById('chatMessages');
    messagesContainer.innerHTML = '';
    
    addMessage('user', item.question);
    addMessage('assistant', item.answer, item.sources);
}

// 刷新历史记录
document.getElementById('refreshHistory')?.addEventListener('click', loadHistory);

// 搜索历史记录
document.getElementById('historySearch')?.addEventListener('input', (e) => {
    const searchTerm = e.target.value.toLowerCase();
    const items = document.querySelectorAll('.history-item');
    
    items.forEach(item => {
        const text = item.textContent.toLowerCase();
        item.style.display = text.includes(searchTerm) ? 'block' : 'none';
    });
});

// 加载统计信息
async function loadStats() {
    try {
        const response = await fetch(`${API_BASE_URL}/stats`);
        
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const data = await response.json();
        
        document.getElementById('totalQuestions').textContent = data.total_questions || 0;
        document.getElementById('totalStudents').textContent = data.total_students || 0;
        document.getElementById('totalDocuments').textContent = data.total_documents || 0;
        document.getElementById('totalChunks').textContent = data.total_chunks || 0;
        
    } catch (error) {
        console.error('加载统计信息失败:', error);
        document.getElementById('totalQuestions').textContent = '错误';
        document.getElementById('totalStudents').textContent = '错误';
        document.getElementById('totalDocuments').textContent = '错误';
        document.getElementById('totalChunks').textContent = '错误';
    }
}

// 刷新统计信息
document.getElementById('refreshStats')?.addEventListener('click', loadStats);

// 加载初始数据
function loadInitialData() {
    // 可以在这里添加初始化逻辑
}

// 收藏问答功能
window.favoriteQA = function(messageId) {
    const messageDiv = document.getElementById(messageId);
    if (!messageDiv) return;
    
    const questionDiv = messageDiv.previousElementSibling;
    if (!questionDiv || !questionDiv.classList.contains('user')) return;
    
    const question = questionDiv.querySelector('.message-bubble').textContent;
    const answer = messageDiv.querySelector('.message-bubble').textContent;
    
    // 使用Storage模块（来自extended.js）
    if (typeof Storage !== 'undefined') {
        const added = Storage.addFavorite('qa', {
            id: messageId,
            question: question,
            answer: answer
        });
        
        if (added) {
            alert('收藏成功！');
            const btn = messageDiv.querySelector('.btn-favorite');
            if (btn) btn.textContent = '⭐ 已收藏';
        } else {
            alert('已经收藏过了');
        }
    }
};
