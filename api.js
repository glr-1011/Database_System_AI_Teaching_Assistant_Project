const API_BASE_URL = 'http://localhost:8000/api';

class API {
    static async request(endpoint, options = {}) {
        const url = `${API_BASE_URL}${endpoint}`;
        const defaultOptions = {
            headers: {
                'Content-Type': 'application/json',
            },
        };

        const config = { ...defaultOptions, ...options };

        try {
            const response = await fetch(url, config);
            
            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.detail || '请求失败');
            }

            return await response.json();
        } catch (error) {
            console.error('API请求错误:', error);
            throw error;
        }
    }

    static async login(studentId) {
        return this.request(`/students/${encodeURIComponent(studentId)}`);
    }

    static async register(studentData) {
        return this.request('/students', {
            method: 'POST',
            body: JSON.stringify(studentData),
        });
    }

    static async updateStudent(studentId, studentData) {
        return this.request(`/students/${encodeURIComponent(studentId)}`, {
            method: 'PUT',
            body: JSON.stringify(studentData),
        });
    }

    static async submitQuestion(questionData) {
        return this.request('/question', {
            method: 'POST',
            body: JSON.stringify(questionData),
        });
    }

    static async submitQuestionWithEntity(questionData) {
        return this.request('/question/with-entity', {
            method: 'POST',
            body: JSON.stringify(questionData),
        });
    }

    static async submitAnswer(answerData) {
        return this.request('/question-item/submit', {
            method: 'POST',
            body: JSON.stringify(answerData),
        });
    }

    static async getQuestions(params = {}) {
        const queryString = new URLSearchParams(params).toString();
        return this.request(`/questions${queryString ? `?${queryString}` : ''}`);
    }

    static async deleteQuestion(questionId) {
        return this.request(`/questions/${questionId}`, {
            method: 'DELETE',
        });
    }

    static async getHealth() {
        return this.request('/health');
    }

    static async getStats() {
        return this.request('/stats');
    }

    static async getHistory(sessionId) {
        return this.request(`/history/${encodeURIComponent(sessionId)}`);
    }

    static async submitQuestionStream(questionData, onChunk, onComplete, onError) {
        const url = `${API_BASE_URL}/question/stream`;
        
        try {
            const response = await fetch(url, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(questionData),
            });

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.detail || '请求失败');
            }

            const reader = response.body.getReader();
            const decoder = new TextDecoder();
            let fullText = '';
            let sources = null;
            let buffer = '';
            let sourcesReceived = false;
            let sourcesBuffer = '';

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;

                const chunk = decoder.decode(value, { stream: true });
                buffer += chunk;
                
                if (buffer.includes('[SOURCES_END]') && !sourcesReceived) {
                    const parts = buffer.split('[SOURCES_END]');
                    if (parts[0]) {
                        fullText += parts[0];
                        onChunk(parts[0]);
                    }
                    sourcesBuffer = parts[1] || '';
                    sourcesReceived = true;
                    buffer = '';
                } else if (!sourcesReceived) {
                    fullText += buffer;
                    onChunk(buffer);
                    buffer = '';
                } else {
                    sourcesBuffer += buffer;
                    buffer = '';
                }
            }

            if (sourcesBuffer) {
                try {
                    sources = JSON.parse(sourcesBuffer);
                    console.log('成功解析来源数据:', sources);
                } catch (e) {
                    console.error('解析来源数据失败:', e);
                    console.error('尝试解析的数据:', sourcesBuffer);
                }
            }

            console.log('流式请求完成，sources:', sources);
            onComplete({ answer: fullText, sources: sources });
        } catch (error) {
            console.error('流式请求错误:', error);
            onError(error);
        }
    }

    static async submitQuestionOffline(questionData) {
        return this.request('/question/offline', {
            method: 'POST',
            body: JSON.stringify(questionData),
        });
    }
}
