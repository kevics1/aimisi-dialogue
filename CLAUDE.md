# 基于游戏角色的AI对话系统

## 项目概述

基于《鸣潮》(Wuthering Waves) 游戏角色"爱弥斯"的 AI 对话系统。使用 ChromaDB 向量数据库存储角色记忆，通过混合检索（向量+关键词）查找相关知识，结合 PAD 情感模型和 Jinja2 提示词模板，生成保持角色一致性的对话。LLM 客户端基于 LangChain 连接 ModelScope MiniMax-M2.5 模型，支持流式响应。

## 已实现功能

| 组件 | 入口文件 | 说明 |
|------|----------|------|
| 数据模型 | `src/models/emotion.py`, `src/models/character.py`, `src/models/memory.py` | EmotionState (PAD)、Character (大五人格+语音台词+情感触发器)、RetrievedMemory |
| 向量数据库 | `src/database/chroma_db.py` | ChromaMemoryStore：双后端(ChromaDB/JSON)、EmbeddingProvider(SentenceTransformer+哈希回退)、hybrid_retrieve(属性增强混合评分) |
| 语义分块 | `src/database/chunking.py` | semantic_chunk(段落/句子边界切分+重叠) + fixed_chunk(短文本策略) |
| 属性提取 | `src/database/attr_extractor.py` | 从文件名/语音类别提取属性标签，查询时计算属性Boost |
| 检索评分 | `src/database/retrieval.py` | hybrid_score(0.6向量+0.2关键词+0.15属性+0.03文件名+0.02重要性)、中文分词 |
| 多Collection | `src/database/collections.py` | MultiCollectionStore：5个Collection(角色档案/性格语音/战斗语音/其他语音/角色故事)、importance_weight加权融合检索 |
| 对话引擎 | `src/core/dialogue_engine.py` | DialogueEngine：依赖注入、YAML配置加载、Jinja2提示词渲染、情感触发检测、记忆检索、语音上下文选择、对话历史跟踪、流式生成 |
| LLM 客户端 | `src/llm/client.py`, `src/llm/config.py` | LangChainLLMClient：基于 LangChain ChatOpenAI，连接 ModelScope MiniMax-M2.5，支持 generate() 和 stream()；LocalLLMClient stub |
| API 端点 | `src/api/routes/dialogue.py` | POST /dialogue/generate（非流式）+ POST /dialogue/generate/stream（SSE 流式） |
| 数据管道 | `scripts/import_aimisi_data.py` | 从 aimisi.json + 语音TXT(含battle_voice/other_voice) 提取记忆，语义分块，属性标注 |
| 初始化脚本 | `scripts/init_aimisi_vector_db.py` | 初始化多Collection向量数据库 |
| 模型下载 | `scripts/download_embedding_model.py` | 一次性下载嵌入模型到本地，避免每次启动联网 |
| 检索测试 | `scripts/test_retrieval.py` | 4个示例查询的混合检索测试 |
| 检索评估 | `scripts/eval_retrieval.py` | MRR@k、Recall@k、NDCG@k 检索质量评估 |
| 角色配置 | `config/characters/aimisi.yaml` | 完整角色定义：大五人格、PAD情感、5个触发器、4个示例对话、5个重要记忆、13个语音映射、完整voice_lines |
| 提示词模板 | `config/prompts/aimisi_system_prompt.j2` | Jinja2 模板：角色身份+情感+记忆+语音上下文+示例对话 |
| 路径常量 | `src/paths.py` | 集中定义所有项目路径常量 |
| 测试 | `tests/` | 37个测试，全部通过（conftest.py 共享夹具） |

## 未实现功能

| 功能 | 说明 |
|------|------|
| 前端 | 无 HTML/CSS/JS，纯后端系统 |
| 对话持久化 | `data/conversations/` 为空，对话历史仅存内存，重启丢失 |
| 多角色支持 | 硬编码为"aimisi"，无 CharacterManager |
| 好感度追踪 | affinity_score 硬编码为 75，无动态计算 |
| TTS/音频 | voice_mappings 映射 .wav 路径，但无代码提供或生成音频 |
| 会话管理 | player_id 和 session_id 字段存在但未使用 |
| 长期记忆更新 | 记忆仅从预填充向量库读取，对话不写回新记忆 |

## 运行命令

```bash
# 安装依赖
pip install -e ".[dev]"

# 下载嵌入模型到本地（首次运行，国内可用 HF_ENDPOINT=https://hf-mirror.com 加速）
python scripts/download_embedding_model.py

# 初始化向量数据库
python scripts/init_aimisi_vector_db.py

# 测试检索质量
python scripts/test_retrieval.py

# 检索质量评估（MRR/Recall/NDCG）
python scripts/eval_retrieval.py --k 3

# 运行测试
python -m pytest -q

# 启动 API 服务（需要设置 LLM API Key）
export AIMISI_LLM_API_KEY=your_api_key_here
uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000

# 测试 API（非流式）
curl -X POST http://localhost:8000/dialogue/generate \
  -H "Content-Type: application/json" \
  -d '{"player_input":"你好","player_id":"p1","session_id":"s1"}'

# 测试 API（流式 SSE）
curl -N -X POST http://localhost:8000/dialogue/generate/stream \
  -H "Content-Type: application/json" \
  -d '{"player_input":"你好","player_id":"p1","session_id":"s1"}'
```

## 架构说明

- **依赖注入**：DialogueEngine 接收 vector_db 和 llm_client 作为构造函数参数，便于替换实现
- **双后端向量存储**：ChromaMemoryStore 优先使用 ChromaDB PersistentClient，不可用时回退到 JSON 文件存储
- **嵌入模型**：默认使用 BAAI/bge-small-zh-v1.5（512维，~90MB），优先从本地 `models/bge-small-zh-v1.5/` 加载；设置 `AIMISI_USE_HASH_EMBEDDING=1` 降级为确定性哈希嵌入
- **多Collection架构**：MultiCollectionStore 管理5个独立Collection（character_profile/personality_voice/battle_voice/other_voice/character_story），共享单个ChromaDB PersistentClient避免锁定冲突
- **语义分块**：按段落/句子边界切分（max_length=300, min_length=80, overlap_sentences=1），battle_voice使用fixed_short策略（max_length=150）
- **属性增强检索**：从文件名提取属性标签（about_person/preference/battle_skill等），查询时计算属性Boost
- **混合检索评分**：`score = 0.6*向量相似度 + 0.2*关键词重叠 + 0.15*属性Boost + 0.03*文件名匹配 + 0.02*重要性`
- **Collection加权**：character_profile(1.0) > character_story(0.9) > personality_voice(0.8) > other_voice(0.7) > battle_voice(0.6)
- **PAD 情感模型**：愉悦度[-1,1]、唤醒度[0,1]、优势度[0,1]，通过关键词触发增量更新，映射到中文标签(兴奋/平静/愤怒/悲伤/中性)
- **LLM 双模式**：有 API Key 时使用 LangChainLLMClient（generate + stream），无 Key 时使用 LocalLLMClient stub
- **SSE 流式**：/dialogue/generate/stream 端点逐 token 返回，事件序列：metadata → token → done

## 重要约定

- 所有文档和配置使用中文
- ChromaDB 集合名：character_profile、personality_voice、battle_voice、other_voice、character_story
- API 响应字段固定：`npc_response`、`emotion_state`、`retrieved_memories`
- 角色配置按 `config/characters/{character_id}.yaml` 命名
- 原始数据位于 `data/raw/aimisi/`，语音子目录使用英文名（personality_voice/、battle_voice/）
- 路径常量集中定义在 `src/paths.py`，禁止在其它文件中重复计算 PROJECT_ROOT

## 环境变量

| 变量 | 默认值 | 必需 | 说明 |
|------|--------|------|------|
| `AIMISI_LLM_API_KEY` | (空) | 是 | ModelScope API Key，未设置时使用 stub |
| `AIMISI_LLM_BASE_URL` | `https://api-inference.modelscope.cn/v1` | 否 | LLM API 地址 |
| `AIMISI_LLM_MODEL` | `MiniMax/MiniMax-M2.5` | 否 | 模型 ID |
| `AIMISI_LLM_MAX_TOKENS` | `256` | 否 | 最大生成 Token 数 |
| `AIMISI_LLM_TEMPERATURE` | `0.7` | 否 | 采样温度 |
| `AIMISI_USE_HASH_EMBEDDING` | `0` | 否 | 设为 `1` 降级为哈希嵌入（无需下载模型） |
| `AIMISI_EMBEDDING_MODEL_PATH` | `models/bge-small-zh-v1.5` | 否 | 本地模型路径，存在则优先加载（无需联网） |
| `HF_ENDPOINT` | (空) | 否 | HuggingFace 镜像地址，国内推荐 `https://hf-mirror.com` |
