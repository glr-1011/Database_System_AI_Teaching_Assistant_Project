// 知识图谱模块 - 从API加载数据
// 注意：knowledgeGraphData 变量由 extended.js 中的 KnowledgeGraphModule 从API加载

// 初始化图谱
let myChart = null;
let currentLevel = 0;
let currentNode = null;

function initGraph() {
    // 检查全局变量是否存在（由 extended.js 设置）
    if (typeof knowledgeGraphData === 'undefined' || !knowledgeGraphData) {
        console.error('知识图谱数据未加载，请等待API加载完成');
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
    
    myChart = echarts.init(graphElement);
    showLevelNodes(0);
    
    myChart.on('click', function(params) {
        if (params.dataType === 'node') {
            const nodeId = params.data.id;
            showNodeDetails(nodeId);
            
            const node = knowledgeGraphData.nodes.find(n => n.id === nodeId);
            if (node && node.category < 2) {
                showChildNodes(nodeId);
            }
        }
    });
}

function showLevelNodes(level) {
    if (!myChart || !knowledgeGraphData) return;
    
    currentLevel = level;
    currentNode = null;
    
    const nodes = knowledgeGraphData.nodes.filter(node => node.category === level);
    const links = [];
    
    const option = {
        title: {
            text: level === 0 ? '一级知识点' : level === 1 ? '二级知识点' : '三级知识点',
            left: 'center'
        },
        tooltip: {
            trigger: 'item',
            formatter: function(params) {
                if (params.dataType === 'node') {
                    return params.data.name;
                } else {
                    return params.data.name;
                }
            }
        },
        legend: {
            data: knowledgeGraphData.categories.map(c => c.name),
            bottom: 10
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
                edgeLength: [80, 120]
            }
        }]
    };
    
    myChart.setOption(option);
    const nodeInfoEl = document.getElementById('nodeInfo');
    if (nodeInfoEl) {
        nodeInfoEl.innerHTML = '<p>点击节点查看详情</p>';
    }
}

function showChildNodes(parentId) {
    if (!myChart || !knowledgeGraphData) return;
    
    currentNode = parentId;
    
    const relatedLinks = knowledgeGraphData.links.filter(link => link.source === parentId);
    const childNodeIds = relatedLinks.map(link => link.target);
    
    const nodes = [
        knowledgeGraphData.nodes.find(n => n.id === parentId),
        ...childNodeIds.map(id => knowledgeGraphData.nodes.find(n => n.id === id))
    ].filter(n => n);
    
    const option = {
        title: {
            text: nodes[0] ? `知识点: ${nodes[0].name}` : '知识点',
            left: 'center'
        },
        tooltip: {
            trigger: 'item',
            formatter: function(params) {
                if (params.dataType === 'node') {
                    return params.data.name;
                } else {
                    return params.data.name;
                }
            }
        },
        legend: {
            data: knowledgeGraphData.categories.map(c => c.name),
            bottom: 10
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
                edgeLength: [80, 120]
            }
        }]
    };
    
    myChart.setOption(option);
}

function showNodeDetails(nodeId) {
    if (!knowledgeGraphData) return;
    
    const node = knowledgeGraphData.nodes.find(n => n.id === nodeId);
    if (!node) return;
    
    const relatedLinks = knowledgeGraphData.links.filter(link => link.source === nodeId || link.target === nodeId);
    
    let html = `<h4>${node.name}</h4>`;
    html += `<p>分类: ${knowledgeGraphData.categories[node.category]?.name || '未知'}</p>`;
    
    if (relatedLinks.length > 0) {
        html += `<div class="relations"><strong>关联关系:</strong>`;
        relatedLinks.forEach(link => {
            if (link.source === nodeId) {
                const targetNode = knowledgeGraphData.nodes.find(n => n.id === link.target);
                html += `<div class="relation-item">${link.name}: ${targetNode ? targetNode.name : link.target}</div>`;
            } else {
                const sourceNode = knowledgeGraphData.nodes.find(n => n.id === link.source);
                html += `<div class="relation-item">被${sourceNode ? sourceNode.name : link.source}${link.name}</div>`;
            }
        });
        html += '</div>';
    }
    
    html += `<div class="ask-question">
        <button onclick="askAboutKnowledge('${node.name}')" class="btn ask-btn">
            💡 提问关于"${node.name}"的问题
        </button>
    </div>`;
    
    const nodeInfoEl = document.getElementById('nodeInfo');
    if (nodeInfoEl) {
        nodeInfoEl.innerHTML = html;
    }
}

function askAboutKnowledge(knowledgeName) {
    const question = `请解释一下"${knowledgeName}"是什么？`;
    
    // 切换到智能问答页面
    if (typeof switchPage === 'function') {
        switchPage('chat');
    } else if (window.switchPage) {
        window.switchPage('chat');
    }
    
    // 设置问题到输入框
    setTimeout(() => {
        const questionInput = document.getElementById('questionInput');
        if (questionInput) {
            questionInput.value = question;
            // 自动调整textarea高度
            questionInput.style.height = 'auto';
            questionInput.style.height = questionInput.scrollHeight + 'px';
        }
    }, 100);
}

function searchNode() {
    if (!knowledgeGraphData) return;
    
    const searchInput = document.getElementById('searchInput');
    if (!searchInput) return;
    
    const searchText = searchInput.value.trim();
    if (!searchText) return;
    
    const matchedNode = knowledgeGraphData.nodes.find(node => 
        node.name.toLowerCase().includes(searchText.toLowerCase())
    );
    
    if (matchedNode) {
        showNodeDetails(matchedNode.id);
        
        const parentLink = knowledgeGraphData.links.find(link => link.target === matchedNode.id);
        if (parentLink) {
            showChildNodes(parentLink.source);
        } else {
            showLevelNodes(matchedNode.category);
        }
    } else {
        alert('未找到匹配的知识点');
    }
}

function initKnowledgeGraphEvents() {
    const backBtn = document.getElementById('backBtn');
    const refreshBtn = document.getElementById('refreshBtn');
    const searchBtn = document.getElementById('searchBtn');
    const searchInput = document.getElementById('searchInput');
    
    if (backBtn) {
        backBtn.addEventListener('click', function() {
            showLevelNodes(0);
        });
    }
    
    if (refreshBtn) {
        refreshBtn.addEventListener('click', function() {
            if (typeof KnowledgeGraphModule !== 'undefined') {
                KnowledgeGraphModule.loadGraphData();
            }
        });
    }
    
    if (searchBtn) {
        searchBtn.addEventListener('click', searchNode);
    }
    
    if (searchInput) {
        searchInput.addEventListener('keypress', function(e) {
            if (e.key === 'Enter') {
                searchNode();
            }
        });
    }
    
    window.addEventListener('resize', function() {
        if (myChart) {
            myChart.resize();
        }
    });
}

function safeInitGraph() {
    const graphElement = document.getElementById('knowledgeGraph');
    if (graphElement && typeof echarts !== 'undefined' && typeof knowledgeGraphData !== 'undefined' && knowledgeGraphData) {
        initGraph();
        initKnowledgeGraphEvents();
        return true;
    }
    return false;
}

window.initKnowledgeGraph = safeInitGraph;
