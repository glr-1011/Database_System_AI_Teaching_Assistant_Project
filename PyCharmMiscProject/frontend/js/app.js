// API配置 - 端口: 8000
const API_BASE_URL = 'http://localhost:8000/api';

// HTML转义函数
function escapeHtml(str) {
    if (!str) return '';
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}

// 全局状态
const state = {
    currentPage: 'chat',
    studentId: 'student_001',
    sessionId: 'session_001',
    questionHistory: [],
    isApiConnected: false
};

// 初始化
document.addEventListener('DOMContentLoaded', async () => {
    initNavigation();
    initChatInput();
    initStudentInfo();
    initConnectionStatus();
    await loadInitialData();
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
            loadHistoryFromServer();
            break;
        case 'favorites':
            loadFavorites();
            break;
        case 'stats':
            loadStats();
            break;
        case 'knowledge-graph':
            if (typeof KnowledgeGraphModule !== 'undefined') {
                KnowledgeGraphModule.init();
            }
            break;
        case 'recommend':
            if (typeof RecommendModule !== 'undefined') {
                RecommendModule.init();
            }
            break;
        case 'courseware':
            if (typeof CoursewareModule !== 'undefined') {
                CoursewareModule.init();
            }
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

// 显示通知
function showNotification(message, type = 'info') {
    const notification = document.createElement('div');
    notification.className = `notification ${type}`;
    notification.textContent = message;
    notification.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        padding: 12px 20px;
        border-radius: 8px;
        color: white;
        font-weight: 500;
        z-index: 10000;
        animation: slideIn 0.3s ease;
        background: ${type === 'error' ? '#ef4444' : type === 'success' ? '#10b981' : '#3b82f6'};
    `;
    
    document.body.appendChild(notification);
    
    setTimeout(() => {
        notification.style.animation = 'slideOut 0.3s ease';
        setTimeout(() => notification.remove(), 300);
    }, 3000);
}

// 聊天输入功能（添加标志位防止重复绑定）
let chatInputInitialized = false;

function initChatInput() {
    // 如果已经初始化过，不再重复绑定事件
    if (chatInputInitialized) {
        return;
    }
    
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
    
    // 标记已初始化
    chatInputInitialized = true;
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
    
    // 获取流式模式设置
    let streamMode = document.getElementById('streamMode').checked;
    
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

// 获取API端点（根据在线/离线模式）
// 使用优化的API接口，包含改进的检索逻辑、问题分类、知识点分类等功能
function getQuestionEndpoint() {
    // 优化接口包含：
    // - 智能查询扩展（中英文术语映射）
    // - 问题分类和知识点分类
    // - 修复的similarity_score和semantic_score计算
    // - MMR多样性重排序
    // - 知识图谱增强
    return `${API_BASE_URL}/question/optimized`;
}

function getQuestionStreamEndpoint() {
    // 使用优化的流式接口
    return `${API_BASE_URL}/question/optimized/stream`;
}

// 普通模式发送问题
async function sendQuestionNormal(question) {
    // 显示加载状态
    const loadingId = addLoadingMessage();
    
    try {
        const endpoint = getQuestionEndpoint();
        // 调试：打印发送的问题
        console.log('发送的问题:', question);
        console.log('问题编码:', new TextEncoder().encode(question));
        
        const response = await fetch(endpoint, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json; charset=utf-8',
                'Accept': 'application/json; charset=utf-8'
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
        
        // 处理API响应格式 {code, message, data}
        if (result.code !== 200) {
            throw new Error(result.message || '请求失败');
        }
        
        const data = result.data;
        
        // 显示回答
        addMessage('assistant', data.answer, data.sources);
        
        // 保存到本地历史
        state.questionHistory.unshift({
            question_id: data.question_id,
            question: question,
            answer: data.answer,
            sources: data.sources,
            timestamp: data.timestamp
        });
        
        // 更新历史记录页面显示
        loadHistory();
        
    } catch (error) {
        removeMessage(loadingId);
        throw error;
    }
}

// 流式模式发送问题
async function sendQuestionStream(question) {
    const messageId = addMessage('assistant', '', null);
    
    try {
        const endpoint = getQuestionStreamEndpoint();
        const response = await fetch(endpoint, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json; charset=utf-8',
                'Accept': 'application/json; charset=utf-8'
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
                            const content = parsed.data?.content || '';
                            fullAnswer += content;
                            updateMessage(messageId, fullAnswer, sources);
                        } else if (parsed.type === 'sources') {
                            sources = parsed.data?.sources || [];
                            updateMessage(messageId, fullAnswer, sources);
                        } else if (parsed.type === 'error') {
                            updateMessage(messageId, parsed.data?.error || '发生错误', null, true);
                        }
                    } catch (e) {
                        console.error('解析SSE数据失败:', e);
                    }
                }
            }
        }
        
        // 保存到本地历史
        if (fullAnswer) {
            state.questionHistory.unshift({
                question_id: `stream_${Date.now()}`,
                question: question,
                answer: fullAnswer,
                sources: sources,
                timestamp: new Date().toISOString()
            });
            
            // 更新历史记录页面显示
            loadHistory();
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
    
    // 添加收藏按钮（仅对AI回答）
    let favoriteBtn = '';
    if (role === 'assistant' && content) {
        favoriteBtn = `<button class="btn-favorite" onclick="favoriteQA('${messageId}')">⭐ 收藏</button>`;
    }
    
    // 构建参考资料HTML
    let sourcesHtml = '';
    if (sources && sources.length > 0) {
        sourcesHtml = `
            <div class="message-sources">
                <div class="sources-header">
                    <span class="sources-icon">📚</span>
                    <span>参考资料</span>
                    <span class="sources-count">(${sources.length})</span>
                </div>
                <div class="sources-list">
                    ${sources.map((source, index) => `
                        <div class="source-item">
                            <span class="source-number">${index + 1}.</span>
                            <div class="source-content">
                                <div class="source-title">${source.source || source.metadata?.source || '未知来源'}</div>
                                <div class="source-meta">
                                    ${source.chapter ? `<span class="source-chapter">章节: ${source.chapter}</span>` : ''}
                                    ${source.page ? `<span class="source-page">页码: ${source.page}</span>` : ''}
                                </div>
                                ${source.content ? `<div class="source-preview">${source.content}</div>` : ''}
                                ${source.relevance_score ? `<div class="source-score">相关度: ${(source.relevance_score * 100).toFixed(1)}%</div>` : ''}
                            </div>
                        </div>
                    `).join('')}
                </div>
            </div>
        `;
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
    
    // 更新参考资料
    const existingSources = messageDiv.querySelector('.message-sources');
    if (sources && sources.length > 0) {
        let sourcesHtml = `
            <div class="message-sources">
                <div class="sources-header">
                    <span class="sources-icon">📚</span>
                    <span>参考资料</span>
                    <span class="sources-count">(${sources.length})</span>
                </div>
                <div class="sources-list">
                    ${sources.map((source, index) => `
                        <div class="source-item">
                            <span class="source-number">${index + 1}.</span>
                            <div class="source-content">
                                <div class="source-title">${source.source || source.metadata?.source || '未知来源'}</div>
                                <div class="source-meta">
                                    ${source.chapter ? `<span class="source-chapter">章节: ${source.chapter}</span>` : ''}
                                    ${source.page ? `<span class="source-page">页码: ${source.page}</span>` : ''}
                                </div>
                                ${source.content ? `<div class="source-preview">${source.content}</div>` : ''}
                                ${source.relevance_score ? `<div class="source-score">相关度: ${(source.relevance_score * 100).toFixed(1)}%</div>` : ''}
                            </div>
                        </div>
                    `).join('')}
                </div>
            </div>
        `;
        
        if (existingSources) {
            existingSources.outerHTML = sourcesHtml;
        } else {
            const messageContent = messageDiv.querySelector('.message-content');
            if (messageContent) {
                const metaDiv = messageContent.querySelector('.message-meta');
                if (metaDiv) {
                    metaDiv.insertAdjacentHTML('beforebegin', sourcesHtml);
                } else {
                    messageContent.innerHTML += sourcesHtml;
                }
            }
        }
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
    
    // 使用marked.js渲染Markdown
    if (typeof marked !== 'undefined') {
        try {
            return marked.parse(content);
        } catch (e) {
            console.error('Markdown渲染失败:', e);
        }
    }
    
    // 简单格式化
    return content
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/\n/g, '<br>');
}

// 从服务器加载历史记录
async function loadHistoryFromServer() {
    try {
        // 同时从三个接口获取数据：智能问答历史、题目练习历史和SQL练习历史
        const [questionResponse, practiceResponse, sqlHistoryResponse] = await Promise.all([
            fetch(`${API_BASE_URL}/question/student/${state.studentId}?page=1&page_size=50`),
            fetch(`${API_BASE_URL}/question-practice-history/student/${state.studentId}?page=1&page_size=50`),
            fetch(`${API_BASE_URL}/sql-history/student/${state.studentId}?page=1&page_size=50`)
        ]);
        
        // 处理智能问答历史
        let serverHistory = [];
        if (questionResponse.ok) {
            const questionResult = await questionResponse.json();
            if (questionResult.code === 200 && questionResult.data) {
                serverHistory = [...serverHistory, ...(questionResult.data.questions || [])];
            }
        }
        
        // 处理题目练习历史
        if (practiceResponse.ok) {
            const practiceResult = await practiceResponse.json();
            if (practiceResult.code === 200 && practiceResult.data) {
                // 转换题目练习格式以匹配历史记录格式
                const practiceHistory = practiceResult.data.map(item => ({
                    question_id: item.id.toString(),
                    question: item.question,
                    answer: item.evaluation || '',
                    timestamp: item.created_at,
                    type: 'practice', // 标记为题目练习
                    score: item.score,
                    is_correct: item.is_correct,
                    user_answer: item.user_answer,
                    correct_answer: item.correct_answer,
                    question_type: item.question_type
                }));
                serverHistory = [...serverHistory, ...practiceHistory];
            }
        }
        
        // 处理SQL练习历史
        if (sqlHistoryResponse.ok) {
            const sqlResult = await sqlHistoryResponse.json();
            if (sqlResult.code === 200 && sqlResult.data) {
                // 转换SQL练习历史格式以匹配历史记录格式
                const sqlHistory = sqlResult.data.map(item => ({
                    question_id: item.id.toString(),
                    question: item.question,
                    answer: item.evaluation || '',
                    timestamp: item.created_at,
                    type: 'sql_practice', // 标记为SQL练习
                    score: item.score,
                    student_sql: item.student_sql,
                    correct_sql: item.correct_sql
                }));
                serverHistory = [...serverHistory, ...sqlHistory];
            }
        }
        
        // 合并服务器历史和本地历史
        state.questionHistory = [...state.questionHistory, ...serverHistory];
        
        // 去重
        const seen = new Set();
        state.questionHistory = state.questionHistory.filter(item => {
            const id = item.question_id || item.id;
            if (seen.has(id)) return false;
            seen.add(id);
            return true;
        });
        
        // 按时间排序
        state.questionHistory.sort((a, b) => {
            const timeA = new Date(a.timestamp || a.created_at);
            const timeB = new Date(b.timestamp || b.created_at);
            return timeB - timeA;
        });
        
        // 刷新历史记录显示
        loadHistory();
        
    } catch (error) {
        console.error('从服务器加载历史记录失败:', error);
        // 如果服务器加载失败，仍然显示本地历史
        loadHistory();
    }
}

// 加载历史记录（本地）
function loadHistory() {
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
    
    historyList.innerHTML = state.questionHistory.map(item => {
        const contentId = item.question_id || item.id;
        const contentType = item.type === 'practice' ? 'practice' : 
                           item.type === 'sql_practice' ? 'sql_practice' : 'question';
        // 转义特殊字符避免JavaScript语法错误
        const escapedQuestion = escapeHtml(item.question);
        const escapedSummary = escapeHtml((item.answer || item.evaluation || '').substring(0, 50));
        return `
        <div class="history-item" data-content-id="${contentId}" data-content-type="${contentType}">
            <div class="history-content">
                <div class="history-question">${escapedQuestion}</div>
                <div class="history-time">${new Date(item.timestamp || item.created_at).toLocaleString('zh-CN')}</div>
            </div>
            <div class="history-actions">
                <button class="btn-favorite">⭐ 收藏</button>
                <button class="btn-delete">🗑️ 删除</button>
            </div>
        </div>
        `;
    }).join('');
    
    // 绑定事件
    document.querySelectorAll('.history-content').forEach(el => {
        el.addEventListener('click', function() {
            const item = this.closest('.history-item');
            const contentId = item.dataset.contentId;
            const contentType = item.dataset.contentType;
            viewHistoryItem(contentId, contentType);
        });
    });
    
    document.querySelectorAll('.btn-favorite').forEach(el => {
        el.addEventListener('click', function() {
            const item = this.closest('.history-item');
            const contentId = item.dataset.contentId;
            const contentType = item.dataset.contentType;
            const question = item.querySelector('.history-question').textContent;
            const summary = question.substring(0, 50);
            toggleFavorite(state.studentId, contentType, contentId, question, summary);
        });
    });
    
    document.querySelectorAll('.btn-delete').forEach(el => {
        el.addEventListener('click', function() {
            const item = this.closest('.history-item');
            const contentId = item.dataset.contentId;
            const contentType = item.dataset.contentType;
            deleteHistoryItem(contentId, contentType);
        });
    });
}

// 删除历史记录项
async function deleteHistoryItem(questionId, contentType) {
    if (!confirm('确定要删除这条历史记录吗？')) {
        return;
    }
    
    // 找到要删除的项，确定类型
    const itemToDelete = state.questionHistory.find(item => String(item.question_id || item.id) === String(questionId));
    const type = contentType || (itemToDelete && itemToDelete.type === 'practice' ? 'practice' : 
                                  itemToDelete && itemToDelete.type === 'sql_practice' ? 'sql_practice' : 'question');
    
    try {
        // 根据类型调用不同的接口
        let url;
        if (type === 'practice') {
            url = `${API_BASE_URL}/question-practice-history/${questionId}`;
        } else if (type === 'sql_practice') {
            url = `${API_BASE_URL}/sql-history/${questionId}`;
        } else {
            url = `${API_BASE_URL}/question/${questionId}`;
        }
        
        const response = await fetch(url, { method: 'DELETE' });
        
        if (response.ok) {
            // 从本地状态中移除
            state.questionHistory = state.questionHistory.filter(item => String(item.question_id || item.id) !== String(questionId));
            loadHistory();
            showNotification('删除成功');
        } else {
            showNotification('删除失败', 'error');
        }
    } catch (error) {
        console.error('删除历史记录失败:', error);
        showNotification('删除失败', 'error');
    }
}

// 切换收藏状态
async function toggleFavorite(studentId, contentType, contentId, contentTitle, contentSummary) {
    try {
        // 先检查是否已收藏
        const checkResponse = await fetch(`${API_BASE_URL}/favorites/check?student_id=${studentId}&content_type=${contentType}&content_id=${contentId}`);
        const checkResult = await checkResponse.json();
        
        if (checkResult.code === 200) {
            if (checkResult.data.is_favorited) {
                // 已收藏，取消收藏
                const response = await fetch(`${API_BASE_URL}/favorites/remove?student_id=${studentId}&content_type=${contentType}&content_id=${contentId}`, {
                    method: 'DELETE'
                });
                const result = await response.json();
                if (result.code === 200) {
                    showNotification('已取消收藏');
                }
            } else {
                // 未收藏，添加收藏
                const response = await fetch(`${API_BASE_URL}/favorites/add`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
                    body: new URLSearchParams({
                        student_id: studentId,
                        content_type: contentType,
                        content_id: contentId,
                        content_title: contentTitle,
                        content_summary: contentSummary
                    })
                });
                const result = await response.json();
                if (result.code === 200) {
                    showNotification('收藏成功');
                }
            }
        }
    } catch (error) {
        console.error('收藏操作失败:', error);
        showNotification('收藏操作失败', 'error');
    }
}

// 查看历史记录详情
async function viewHistoryItem(contentId, contentType) {
    try {
        let url;
        if (contentType === 'practice') {
            url = `${API_BASE_URL}/question-practice-history/${contentId}`;
        } else if (contentType === 'sql_practice') {
            url = `${API_BASE_URL}/sql-history/${contentId}`;
        } else {
            url = `${API_BASE_URL}/question/${contentId}`;
        }
        
        const response = await fetch(url);
        
        if (response.ok) {
            const result = await response.json();
            
            if (result.code === 200) {
                // 显示详情弹窗
                showHistoryDetail(result.data);
            }
        } else {
            showNotification('获取详情失败', 'error');
        }
    } catch (error) {
        console.error('获取详情失败:', error);
        showNotification('获取详情失败', 'error');
    }
}

// 显示历史记录详情弹窗
function showHistoryDetail(data) {
    const modal = document.createElement('div');
    modal.className = 'detail-modal';
    modal.innerHTML = `
        <div class="modal-content">
            <div class="modal-header">
                <h3>详情</h3>
                <button class="close-btn" onclick="this.parentElement.parentElement.parentElement.remove()">✕</button>
            </div>
            <div class="modal-body">
                <div class="detail-item">
                    <span class="detail-label">问题：</span>
                    <span class="detail-value">${data.question || data.content_title || 'N/A'}</span>
                </div>
                ${data.student_sql ? `<div class="detail-item">
                    <span class="detail-label">学生SQL：</span>
                    <pre class="detail-value">${data.student_sql}</pre>
                </div>` : ''}
                ${data.correct_sql ? `<div class="detail-item">
                    <span class="detail-label">正确SQL：</span>
                    <pre class="detail-value">${data.correct_sql}</pre>
                </div>` : ''}
                ${data.evaluation ? `<div class="detail-item">
                    <span class="detail-label">评估：</span>
                    <span class="detail-value">${data.evaluation}</span>
                </div>` : ''}
                ${data.score ? `<div class="detail-item">
                    <span class="detail-label">得分：</span>
                    <span class="detail-value">${Math.round(data.score * 100)}分</span>
                </div>` : ''}
                ${data.answer ? `<div class="detail-item">
                    <span class="detail-label">回答：</span>
                    <span class="detail-value">${data.answer}</span>
                </div>` : ''}
                <div class="detail-item">
                    <span class="detail-label">时间：</span>
                    <span class="detail-value">${new Date(data.timestamp || data.created_at).toLocaleString('zh-CN')}</span>
                </div>
            </div>
        </div>
    `;
    document.body.appendChild(modal);
    
    // 添加点击外部关闭功能
    modal.addEventListener('click', function(e) {
        if (e.target === modal) {
            modal.remove();
        }
    });
}

// 加载收藏列表
async function loadFavorites() {
    const favoriteList = document.getElementById('favoriteList');
    
    try {
        const response = await fetch(`${API_BASE_URL}/favorites/student/${state.studentId}`);
        const result = await response.json();
        
        if (result.code === 200) {
            const favorites = result.data;
            
            if (favorites.length === 0) {
                favoriteList.innerHTML = `
                    <div class="empty-state">
                        <span class="empty-icon">⭐</span>
                        <p>暂无收藏</p>
                    </div>
                `;
                return;
            }
            
            favoriteList.innerHTML = favorites.map(item => {
                const escapedTitle = escapeHtml(item.content_title);
                const contentTypeLabel = item.content_type === 'question' ? '智能问答' : 
                                        item.content_type === 'question_item' ? '题目练习' : 'SQL练习';
                return `
                <div class="favorite-item" data-content-id="${item.content_id}" data-content-type="${item.content_type}">
                    <div class="favorite-content">
                        <div class="favorite-title">${escapedTitle}</div>
                        <div class="favorite-type">${contentTypeLabel}</div>
                        <div class="favorite-time">${new Date(item.created_at).toLocaleString('zh-CN')}</div>
                    </div>
                    <div class="favorite-actions">
                        <button class="btn-delete">🗑️ 删除</button>
                    </div>
                </div>
                `;
            }).join('');
            
            // 绑定事件
            document.querySelectorAll('.favorite-content').forEach(el => {
                el.addEventListener('click', function() {
                    const item = this.closest('.favorite-item');
                    const contentId = item.dataset.contentId;
                    const contentType = item.dataset.contentType;
                    viewFavoriteDetail(contentId, contentType);
                });
            });
            
            document.querySelectorAll('.favorite-item .btn-delete').forEach(el => {
                el.addEventListener('click', function() {
                    const item = this.closest('.favorite-item');
                    const contentId = item.dataset.contentId;
                    const contentType = item.dataset.contentType;
                    removeFavorite(state.studentId, contentType, contentId);
                });
            });
        }
    } catch (error) {
        console.error('加载收藏列表失败:', error);
        favoriteList.innerHTML = `
            <div class="empty-state">
                <span class="empty-icon">❌</span>
                <p>加载失败</p>
            </div>
        `;
    }
}

// 移除收藏
async function removeFavorite(studentId, contentType, contentId) {
    if (!confirm('确定要取消收藏吗？')) {
        return;
    }
    
    try {
        const response = await fetch(`${API_BASE_URL}/favorites/remove?student_id=${studentId}&content_type=${contentType}&content_id=${contentId}`, {
            method: 'DELETE'
        });
        
        const result = await response.json();
        
        if (result.code === 200) {
            showNotification('已取消收藏');
            loadFavorites();
        } else {
            showNotification('取消收藏失败', 'error');
        }
    } catch (error) {
        console.error('取消收藏失败:', error);
        showNotification('取消收藏失败', 'error');
    }
}

// 查看收藏详情
async function viewFavoriteDetail(contentId, contentType) {
    viewHistoryItem(contentId, contentType);
}

// 原始删除逻辑保留供其他调用
async function deleteHistoryItemOriginal(questionId) {
    if (!confirm('确定要删除这条历史记录吗？')) {
        return;
    }
    
    // 找到要删除的项，确定类型
    const itemToDelete = state.questionHistory.find(item => String(item.question_id || item.id) === String(questionId));
    const isPractice = itemToDelete && itemToDelete.type === 'practice';
    
    try {
        // 根据类型调用不同的接口
        const url = isPractice 
            ? `${API_BASE_URL}/question-item/${questionId}` 
            : `${API_BASE_URL}/question/${questionId}`;
        
        const response = await fetch(url, {
            method: 'DELETE',
            headers: {
                'Content-Type': 'application/json; charset=utf-8'
            }
        });
        
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const result = await response.json();
        
        if (result.code === 200) {
            // 从本地状态中移除（确保类型一致）
            state.questionHistory = state.questionHistory.filter(item => String(item.question_id || item.id) !== String(questionId));
            // 刷新显示
            loadHistory();
            showNotification('删除成功', 'success');
        } else {
            showNotification('删除失败: ' + (result.message || '未知错误'), 'error');
        }
    } catch (error) {
        console.error('删除历史记录失败:', error);
        showNotification('删除失败: ' + error.message, 'error');
    }
}

// 删除所有历史记录
async function deleteAllHistory() {
    if (!confirm('确定要删除所有历史记录吗？')) {
        return;
    }
    
    try {
        // 同时调用两个删除接口：智能问答历史和题目练习历史
        const [questionResponse, practiceResponse] = await Promise.all([
            fetch(`${API_BASE_URL}/question/student/${state.studentId}`, {
                method: 'DELETE',
                headers: {
                    'Content-Type': 'application/json; charset=utf-8'
                }
            }),
            fetch(`${API_BASE_URL}/question-item/student/${state.studentId}`, {
                method: 'DELETE',
                headers: {
                    'Content-Type': 'application/json; charset=utf-8'
                }
            })
        ]);
        
        // 检查两个请求是否都成功
        if (!questionResponse.ok || !practiceResponse.ok) {
            throw new Error(`删除失败，状态码: question=${questionResponse.status}, practice=${practiceResponse.status}`);
        }
        
        // 清空本地状态
        state.questionHistory = [];
        // 刷新显示
        loadHistory();
        showNotification('所有历史记录已删除', 'success');
    } catch (error) {
        console.error('删除所有历史记录失败:', error);
        showNotification('删除失败: 网络错误', 'error');
    }
}

// 确保页面刷新时重新加载历史记录
window.addEventListener('load', async () => {
    await loadHistoryFromServer();
});

// 查看历史记录详情
function viewHistoryItem(questionId) {
    const item = state.questionHistory.find(q => (q.question_id || q.id) === questionId);
    if (!item) return;
    
    // 切换到聊天页面
    switchPage('chat');
    
    // 显示历史问答
    const messagesContainer = document.getElementById('chatMessages');
    messagesContainer.innerHTML = '';
    
    addMessage('user', item.question);
    addMessage('assistant', item.answer, item.sources);
}

// 搜索历史记录
function searchHistory() {
    const searchInput = document.getElementById('historySearch');
    const searchText = searchInput.value.trim().toLowerCase();
    
    const historyList = document.getElementById('historyList');
    
    if (!searchText) {
        loadHistory();
        return;
    }
    
    const filteredHistory = state.questionHistory.filter(item => {
        return item.question.toLowerCase().includes(searchText);
    });
    
    if (filteredHistory.length === 0) {
        historyList.innerHTML = `
            <div class="empty-state">
                <span class="empty-icon">🔍</span>
                <p>未找到匹配的历史记录</p>
            </div>
        `;
        return;
    }
    
    historyList.innerHTML = filteredHistory.map(item => `
        <div class="history-item" onclick="viewHistoryItem('${item.question_id || item.id}')">
            <div class="history-question">${item.question}</div>
            <div class="history-time">${new Date(item.timestamp || item.created_at).toLocaleString('zh-CN')}</div>
        </div>
    `).join('');
}

// 刷新历史记录
async function refreshHistory() {
    await loadHistoryFromServer();
}

// 加载统计信息
async function loadStats() {
    try {
        const response = await fetch(`${API_BASE_URL}/stats`);
        
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const result = await response.json();
        const data = result.data || result;
        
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
async function loadInitialData() {
    // 检查API连接状态
    checkApiConnection();
    
    // 从服务器加载历史记录
    await loadHistoryFromServer();
    
    // 绑定搜索历史记录按钮
        const searchHistoryBtn = document.getElementById('refreshHistory');
        if (searchHistoryBtn) {
            searchHistoryBtn.textContent = '搜索';
            searchHistoryBtn.addEventListener('click', searchHistory);
        }
        
        // 绑定删除所有历史记录按钮
        const deleteAllHistoryBtn = document.getElementById('deleteAllHistory');
        if (deleteAllHistoryBtn) {
            deleteAllHistoryBtn.addEventListener('click', deleteAllHistory);
        }
    
    // 绑定搜索输入框回车事件
    const historySearchInput = document.getElementById('historySearch');
    if (historySearchInput) {
        historySearchInput.addEventListener('keypress', function(e) {
            if (e.key === 'Enter') {
                searchHistory();
            }
        });
    }
}

// 检查API连接状态
async function checkApiConnection() {
    try {
        const response = await fetch(`${API_BASE_URL}/health`, { method: 'GET' });
        state.isApiConnected = response.ok;
        updateConnectionStatus();
    } catch (error) {
        state.isApiConnected = false;
        updateConnectionStatus();
    }
}

// 更新连接状态显示
function updateConnectionStatus() {
    const statusDot = document.getElementById('statusDot');
    const statusText = document.getElementById('statusText');
    
    if (statusDot && statusText) {
        if (state.isApiConnected) {
            statusDot.className = 'status-dot online';
            statusText.textContent = '已连接';
        } else {
            statusDot.className = 'status-dot offline';
            statusText.textContent = '未连接';
        }
    }
}

// 初始化连接状态
function initConnectionStatus() {
    checkApiConnection();
    // 每30秒检查一次连接状态
    setInterval(checkApiConnection, 30000);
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
        const favorites = Storage.get('favorites') || [];
        favorites.push({
            question,
            answer,
            timestamp: new Date().toISOString()
        });
        Storage.set('favorites', favorites);
        alert('已收藏到"我的收藏"');
    }
};

// 导出状态供其他模块使用
window.AppState = state;
