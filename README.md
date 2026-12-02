# LangChain 文本嵌入实践

基于 LangChain 与本地 Embedding 模型的中文文本向量化实验，覆盖从 Embedding 调用、情感分类、文本分块到向量库检索的完整链路。

## 内容概览

| 章节 | 内容 |
| --- | --- |
| 1 | 调用通义 Embedding API 生成文本向量 |
| 2 | 用向量 + 逻辑回归做小样本情感分类 |
| 3 | 本地 Qwen3-Embedding-0.6B 生成句向量（均值池化） |
| 4 | 换用更大规模评论数据集训练分类器 |
| 5 | TF-IDF + 网格搜索 + 分层 5 折交叉验证 |
| 6 | 魔搭 BGE-small-zh-v1.5 + 逻辑回归（5 折准确率约 0.92） |
| 7 | 中文文本分块（RecursiveCharacterTextSplitter） |
| 8 | Chroma 向量库持久化与语义检索 |

## 目录结构

```
langchain-embedding-demo/
├── langchain_embedding.ipynb   # 主实验 notebook
├── data/
│   ├── data_single.csv         # 课程评论小样本（300 条）
│   ├── sentiment_data.csv      # 商品评论小样本（300 条）
│   └── 政策文件test.txt         # 制度文本，用于分块与检索演示
├── .env.example                # 环境变量模板
├── requirements.txt
├── .gitignore
└── LICENSE
```

## 环境准备

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

需要 Python 3.10 及以上版本。首次运行本地模型时会自动下载权重，建议预留约 2GB 磁盘空间。

## 配置

复制环境变量模板并填入自己的 DashScope API Key：

```bash
cp .env.example .env
```

```dotenv
DASHSCOPE_API_KEY=sk-your-api-key-here
# 如使用私有 MaaS 部署，可填写自定义服务地址
# DASHSCOPE_BASE_URL=https://your-endpoint/api/v1
```

## 运行

```bash
jupyter notebook langchain_embedding.ipynb
```

按章节顺序执行即可。首次运行会下载 `Qwen/Qwen3-Embedding-0.6B` 与 `AI-ModelScope/bge-small-zh-v1.5`，国内网络可保留 notebook 中已设置的 `HF_ENDPOINT=https://hf-mirror.com`。

## 数据说明

仓库仅包含从原始数据中分层抽样得到的 **300 条小样本**，用于演示流程与保证开箱可跑：

- `data/data_single.csv`：`review,label` 两列，标签为 `正面` / `负面`
- `data/sentiment_data.csv`：`review,label` 两列，标签为 `positive` / `neutral` / `negative`

原始完整数据集未随仓库分发，如需复现完整实验，请自行准备相同格式的 CSV 并替换 `data/` 下的文件。

## 实验结果参考

| 方案 | 指标 |
| --- | --- |
| 30 条人工样本 + Qwen3-Embedding | 测试集准确率约 0.33（样本过少） |
| TF-IDF + 逻辑回归（完整数据） | 5 折平均准确率约 0.78 |
| BGE-small-zh-v1.5 + 逻辑回归（完整数据） | 5 折平均准确率约 0.92，macro-F1 约 0.92 |

使用仓库内小样本运行时，指标会与上表存在差异。

## License

[MIT](LICENSE)
