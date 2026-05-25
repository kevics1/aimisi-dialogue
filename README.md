# 基于游戏角色的 AI 对话系统

> **English**: An AI dialogue system based on the Wuthering Waves game character "Aimisi", featuring ChromaDB vector storage, PAD emotion model, and hybrid retrieval for character-consistent conversations.

基于《鸣潮》(Wuthering Waves) 游戏角色**"爱弥斯"**的 AI 对话系统。通过 ChromaDB 向量数据库存储角色记忆，混合检索相关知识，结合 PAD 情感模型和 Jinja2 提示词模板，生成保持角色一致性的对话。

## 功能特性

- **角色一致性对话** — 基于大五人格、语音台词、情感触发器构建角色画像，LLM 生成始终符合人设的回复
- **五维混合检索** — 向量相似度(60%) + 关键词重叠(20%) + 属性Boost(15%) + 文件名匹配(3%) + 重要性(2%)，精准定位角色知识
- **PAD 情感模型** — 愉悦度/唤醒度/优势度三维情感状态，关键词触发增量更新，映射到兴奋/平静/愤怒/悲伤/中性标签
- **多 Collection 架构** — 5 个独立 Collection（角色档案/性格语音/战斗语音/其他语音/角色故事），加权融合检索
- **SSE 流式响应** — 逐 token 实时返回生成内容，先推送情感状态和检索记忆元数据
- **检索质量评估** — 内置 MRR@k、Recall@k、NDCG@k 指标，量化检索效果

## 系统架构

```
┌─────────────┐    ┌──────────────┐    ┌─────────────────┐
│  原始数据     │───→│  数据导入脚本  │───→│  ChromaDB 向量库  │
│ aimisi.json  │    │ import_data  │    │  5 Collections  │
│ voice/*.txt  │    │ 语义分块+属性  │    │  139 条记忆      │
└─────────────┘    └──────────────┘    └────────┬────────┘
                                                 │
                                                 ▼
┌─────────────┐    ┌──────────────┐    ┌─────────────────┐
│  FastAPI     │◄───│ DialogueEngine│◄───│  混合检索评分     │
│  /generate   │    │ 情感+记忆+LLM │    │  向量+关键词+属性  │
│  /stream     │    │ Jinja2 渲染   │    │  +文件名+重要性   │
└─────────────┘    └──────────────┘    └─────────────────┘
```

## 技术栈

| 类别 | 技术 |
|------|------|
| 语言 | Python 3.10+ |
| Web 框架 | FastAPI + Uvicorn |
| 向量数据库 | ChromaDB (PersistentClient) |
| 嵌入模型 | BAAI/bge-small-zh-v1.5 (512维) |
| LLM | LangChain + ModelScope MiniMax-M2.5 |
| 分词 | jieba |
| 模板 | Jinja2 |
| 数据校验 | Pydantic v2 |

## 快速开始

### 环境要求

- Python 3.10 或更高版本
- 网络环境：需访问 HuggingFace 下载嵌入模型（国内建议配置 `HF_ENDPOINT=https://hf-mirror.com`）
- ModelScope API Key（用于 LLM 调用；未设置时使用 stub 模式返回固定回复）

### 安装步骤

```bash
# 1. 克隆项目
git clone <repository-url>
cd aimisi-dialogue

# 2. 安装依赖（含开发工具）
pip install -e ".[dev]"

# 3. 初始化向量数据库（首次运行需下载嵌入模型，约 90MB）
python scripts/init_aimisi_vector_db.py

# 4. 启动 API 服务
uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000
```

> 首次初始化向量库时，`sentence-transformers` 会自动下载 `BAAI/bge-small-zh-v1.5` 模型。国内网络环境下，请设置环境变量 `HF_ENDPOINT=https://hf-mirror.com` 使用镜像源。
>
> 如需跳过模型下载（使用哈希嵌入代替），设置 `AIMISI_USE_HASH_EMBEDDING=1`，但检索质量会显著下降。

### 环境变量

在项目根目录创建 `.env` 文件，或直接设置环境变量：

| 变量 | 默认值 | 必需 | 说明 |
|------|--------|------|------|
| `AIMISI_LLM_API_KEY` | (空) | 是 | ModelScope API Key，未设置时使用 stub |
| `AIMISI_LLM_BASE_URL` | `https://api-inference.modelscope.cn/v1` | 否 | LLM API 地址 |
| `AIMISI_LLM_MODEL` | `MiniMax/MiniMax-M2.5` | 否 | 模型 ID |
| `AIMISI_LLM_MAX_TOKENS` | `256` | 否 | 最大生成 Token 数 |
| `AIMISI_LLM_TEMPERATURE` | `0.7` | 否 | 采样温度 |
| `AIMISI_USE_HASH_EMBEDDING` | `0` | 否 | 设为 `1` 降级为哈希嵌入（无需下载模型） |
| `HF_ENDPOINT` | (空) | 否 | HuggingFace 镜像地址，国内推荐 `https://hf-mirror.com` |

`.env` 文件示例：

```env
AIMISI_LLM_API_KEY=your_api_key_here
AIMISI_LLM_BASE_URL=https://api-inference.modelscope.cn/v1
AIMISI_LLM_MODEL=MiniMax/MiniMax-M2.5
HF_ENDPOINT=https://hf-mirror.com
```

## 使用方式

### 非流式对话

```bash
curl -X POST http://localhost:8000/dialogue/generate \
  -H "Content-Type: application/json" \
  -d '{"player_input":"你好，爱弥斯","player_id":"p1","session_id":"s1"}'
```

响应示例：

```json
{
  "npc_response": "嗯~你好呀！今天想聊些什么呢？",
  "emotion_state": {
    "pleasure": 0.3,
    "arousal": 0.5,
    "dominance": 0.6,
    "label": "平静"
  },
  "retrieved_memories": [
    {
      "content": "自我介绍：...",
      "score": 0.85,
      "metadata": { "memory_type": "personality_voice", "source_key": "自我介绍" }
    }
  ]
}
```

### 流式对话 (SSE)

```bash
curl -N -X POST http://localhost:8000/dialogue/generate/stream \
  -H "Content-Type: application/json" \
  -d '{"player_input":"战斗时会说什么？","player_id":"p1","session_id":"s1"}'
```

SSE 事件序列：

```
data: {"type": "metadata", "emotion_state": {...}, "retrieved_memories": [...]}

data: {"type": "token", "content": "嗯"}
data: {"type": "token", "content": "~"}
data: {"type": "token", "content": "战斗"}
...

data: {"type": "done", "npc_response": "嗯~战斗的时候..."}
```

1. **metadata** — 首个事件，包含当前情感状态和检索到的记忆
2. **token** — 逐 token 返回生成内容
3. **done** — 最终事件，包含完整回复文本

### 检索测试与评估

```bash
# 快速检索测试（4 个示例查询）
python scripts/test_retrieval.py

# 检索质量评估（MRR/Recall/NDCG 指标）
python scripts/eval_retrieval.py --k 3
```

### 运行测试

```bash
python -m pytest tests/ -v
```

## 项目结构

```
基于游戏角色的AI对话系统/
├── config/
│   ├── characters/
│   │   └── aimisi.yaml          # 角色配置（人格/情感/触发器/语音映射）
│   └── prompts/
│       └── aimisi_system_prompt.j2  # Jinja2 系统提示词模板
├── data/
│   ├── raw/aimisi/              # 原始数据
│   │   ├── aimisi.json          # 角色数据（档案/语音/故事）
│   │   ├── personality_voice/   # 性格语音（心声/闲趣/关于X...）
│   │   ├── battle_voice/        # 战斗语音（普攻/共鸣技能/受击...）
│   │   └── other_voice/         # 其他语音（突破/入队/感知...）
│   └── chroma_db/               # ChromaDB 持久化存储（自动生成）
├── scripts/
│   ├── import_aimisi_data.py    # 数据导入（JSON+TXT→记忆条目）
│   ├── init_aimisi_vector_db.py # 初始化向量数据库
│   ├── test_retrieval.py        # 检索测试
│   └── eval_retrieval.py        # 检索质量评估
├── src/
│   ├── api/                     # FastAPI 应用
│   │   ├── app.py               # 应用入口
│   │   └── routes/dialogue.py   # 对话端点（/generate + /stream）
│   ├── core/
│   │   └── dialogue_engine.py   # 对话引擎（检索+情感+LLM）
│   ├── database/
│   │   ├── chroma_db.py         # ChromaDB 存储（双后端+嵌入+检索）
│   │   ├── collections.py       # 多 Collection 管理（5个+加权融合）
│   │   ├── chunking.py          # 语义分块（段落/句子边界）
│   │   ├── attr_extractor.py    # 属性提取（文件名→标签→Boost）
│   │   └── retrieval.py         # 混合评分公式+中文分词
│   ├── llm/
│   │   ├── client.py            # LangChain LLM 客户端
│   │   ├── config.py            # LLM 配置（环境变量）
│   │   └── stub.py              # Stub 客户端（无 API Key 时使用）
│   ├── models/                  # 数据模型（Emotion/Character/Memory）
│   └── paths.py                 # 路径常量
├── tests/                       # 37 个测试
├── pyproject.toml               # 项目配置
└── .env                         # 环境变量（不提交到版本库）
```

## 配置说明

### 角色配置

`config/characters/aimisi.yaml` 定义了角色的完整画像：

- **大五人格**：外向性 0.75、宜人性 0.8、尽责性 0.7、神经质 0.4、开放性 0.85
- **PAD 情感基线**：初始情感状态
- **情感触发器**：5 个关键词→情感增量映射
- **语音映射**：13 个语音类别→音频文件路径
- **示例对话**：4 组玩家-NPC 对话对
- **重要记忆**：5 条高优先级记忆

### 提示词模板

`config/prompts/aimisi_system_prompt.j2` 使用 Jinja2 语法，组合以下上下文生成系统提示词：

1. 角色身份（名字/称号/背景/说话风格）
2. 当前情感状态（PAD 值+中文标签）
3. 检索到的相关记忆
4. 语音上下文（匹配当前话题的语音台词）
5. 示例对话

## 已知限制

| 限制 | 说明 |
|------|------|
| 无前端 | 纯后端 API 系统，无 HTML/CSS/JS 界面 |
| 对话不持久化 | 对话历史仅存内存，服务重启后丢失 |
| 单角色 | 硬编码为"爱弥斯"，不支持多角色切换 |
| 好感度固定 | affinity_score 硬编码为 75，无动态计算 |
| 无 TTS | 语音映射指向 .wav 文件，但无音频生成或播放功能 |
| 会话管理未实现 | player_id 和 session_id 字段存在但未实际使用 |
| 无长期记忆更新 | 记忆仅从预填充向量库读取，对话不写回新记忆 |

## 许可证

MIT
