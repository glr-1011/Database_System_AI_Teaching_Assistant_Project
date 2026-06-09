// 认证模块
const AuthModule = {
    currentUser: null,
    
    init: function() {
        // 检查本地存储的登录状态
        this.checkLoginStatus();
        
        // 绑定事件
        document.getElementById('showLoginBtn')?.addEventListener('click', () => this.showLoginModal());
        document.getElementById('showRegisterBtn')?.addEventListener('click', () => this.showRegisterModal());
        document.getElementById('logoutBtn')?.addEventListener('click', () => this.logout());
        
        // 表单提交
        document.getElementById('loginForm')?.addEventListener('submit', (e) => this.handleLogin(e));
        document.getElementById('registerForm')?.addEventListener('submit', (e) => this.handleRegister(e));
        
        // 切换登录/注册
        document.getElementById('switchToRegister')?.addEventListener('click', (e) => {
            e.preventDefault();
            this.closeModal('loginModal');
            this.showRegisterModal();
        });
        
        document.getElementById('switchToLogin')?.addEventListener('click', (e) => {
            e.preventDefault();
            this.closeModal('registerModal');
            this.showLoginModal();
        });
        
        // 模态框关闭
        document.querySelectorAll('.modal-close').forEach(btn => {
            btn.addEventListener('click', (e) => {
                const modal = e.target.closest('.modal');
                if (modal) {
                    this.closeModal(modal.id);
                }
            });
        });
        
        // 点击模态框外部关闭
        document.querySelectorAll('.modal').forEach(modal => {
            modal.addEventListener('click', (e) => {
                if (e.target === modal) {
                    this.closeModal(modal.id);
                }
            });
        });
    },
    
    checkLoginStatus: function() {
        const userStr = localStorage.getItem('currentUser');
        if (userStr) {
            try {
                this.currentUser = JSON.parse(userStr);
                this.updateUIForLoggedIn();
            } catch (e) {
                console.error('解析用户信息失败:', e);
                localStorage.removeItem('currentUser');
            }
        }
    },
    
    showLoginModal: function() {
        document.getElementById('loginModal').classList.add('active');
    },
    
    showRegisterModal: function() {
        document.getElementById('registerModal').classList.add('active');
    },
    
    closeModal: function(modalId) {
        document.getElementById(modalId)?.classList.remove('active');
    },
    
    async handleLogin(e) {
        e.preventDefault();
        
        const studentId = document.getElementById('loginStudentId').value.trim();
        const password = document.getElementById('loginPassword').value;
        
        if (!studentId || !password) {
            alert('请填写完整信息');
            return;
        }
        
        try {
            // 调用后端API获取学生信息
            const response = await fetch(`${API_BASE_URL}/students/${encodeURIComponent(studentId)}`);
            
            if (!response.ok) {
                throw new Error('学生不存在');
            }
            
            const result = await response.json();
            
            if (result.code === 200 && result.data) {
                // 登录成功（简化版本，实际应该验证密码）
                this.currentUser = result.data;
                localStorage.setItem('currentUser', JSON.stringify(result.data));
                
                // 更新全局状态
                if (typeof state !== 'undefined') {
                    state.studentId = result.data.student_id;
                    state.sessionId = `session_${Date.now()}`;
                }
                
                this.updateUIForLoggedIn();
                this.closeModal('loginModal');
                
                // 清空表单
                document.getElementById('loginForm').reset();
                
                alert('登录成功！');
            } else {
                alert('学生不存在');
            }
        } catch (error) {
            console.error('登录失败:', error);
            alert('登录失败：' + error.message);
        }
    },
    
    async handleRegister(e) {
        e.preventDefault();
        
        const studentId = document.getElementById('registerStudentId').value.trim();
        const name = document.getElementById('registerName').value.trim();
        const email = document.getElementById('registerEmail').value.trim();
        const password = document.getElementById('registerPassword').value;
        const passwordConfirm = document.getElementById('registerPasswordConfirm').value;
        
        if (!studentId || !name || !password) {
            alert('请填写完整信息');
            return;
        }
        
        if (password !== passwordConfirm) {
            alert('两次输入的密码不一致');
            return;
        }
        
        if (password.length < 6) {
            alert('密码长度至少6位');
            return;
        }
        
        try {
            // 调用后端API进行注册
            const studentData = {
                student_id: studentId,
                name: name,
                email: email || null,
                password: password
            };
            
            const response = await fetch(`${API_BASE_URL}/students`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(studentData)
            });
            
            const result = await response.json();
            
            if (response.ok && result.code === 200) {
                alert('注册成功！请登录');
                this.closeModal('registerModal');
                this.showLoginModal();
                
                // 清空表单
                document.getElementById('registerForm').reset();
                
                // 自动填充学生ID到登录表单
                document.getElementById('loginStudentId').value = studentId;
            } else {
                alert(result.message || '注册失败');
            }
        } catch (error) {
            console.error('注册失败:', error);
            alert('注册失败：' + error.message);
        }
    },
    
    logout: function() {
        if (confirm('确定要退出登录吗？')) {
            this.currentUser = null;
            localStorage.removeItem('currentUser');
            
            // 重置全局状态
            if (typeof state !== 'undefined') {
                state.studentId = 'guest';
                state.sessionId = 'default';
            }
            
            this.updateUIForLoggedOut();
            
            // 清空聊天记录
            const chatMessages = document.getElementById('chatMessages');
            if (chatMessages) {
                chatMessages.innerHTML = `
                    <div class="welcome-message">
                        <div class="welcome-icon">🤖</div>
                        <h3>你好！我是数据库课程AI助教</h3>
                        <p>请先登录以使用完整功能</p>
                    </div>
                `;
            }
            
            alert('已退出登录');
        }
    },
    
    updateUIForLoggedIn: function() {
        document.getElementById('authSection').style.display = 'none';
        document.getElementById('studentInfo').style.display = 'flex';
        
        if (this.currentUser) {
            document.getElementById('studentName').textContent = this.currentUser.name || '学生';
            document.getElementById('studentIdDisplay').textContent = this.currentUser.student_id;
        }
    },
    
    updateUIForLoggedOut: function() {
        document.getElementById('authSection').style.display = 'flex';
        document.getElementById('studentInfo').style.display = 'none';
    },
    
    // 模拟登录（实际应调用后端API）
    mockLogin: function(studentId, password) {
        // 从localStorage获取注册的用户
        const usersStr = localStorage.getItem('registeredUsers');
        const users = usersStr ? JSON.parse(usersStr) : {};
        
        // 默认测试账号
        if (studentId === 'student_001' && password === '123456') {
            return {
                student_id: 'student_001',
                name: '测试学生',
                email: 'test@example.com'
            };
        }
        
        // 检查注册用户
        if (users[studentId] && users[studentId].password === password) {
            return {
                student_id: studentId,
                name: users[studentId].name,
                email: users[studentId].email
            };
        }
        
        return null;
    },
    
    // 模拟注册（实际应调用后端API）
    mockRegister: function(studentId, name, email, password) {
        const usersStr = localStorage.getItem('registeredUsers');
        const users = usersStr ? JSON.parse(usersStr) : {};
        
        // 检查是否已存在
        if (users[studentId]) {
            return false;
        }
        
        // 保存用户
        users[studentId] = {
            name: name,
            email: email,
            password: password,
            registeredAt: new Date().toISOString()
        };
        
        localStorage.setItem('registeredUsers', JSON.stringify(users));
        return true;
    },
    
    isLoggedIn: function() {
        return this.currentUser !== null;
    },
    
    getCurrentUser: function() {
        return this.currentUser;
    }
};

// 初始化认证模块
document.addEventListener('DOMContentLoaded', () => {
    AuthModule.init();
});

// 导出到全局
window.AuthModule = AuthModule;
