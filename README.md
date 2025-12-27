# GazeRAG

Gaze-based Retrieval-Augmented Generation

## 项目简介

本项目实现了基于注视数据的检索增强生成（GazeRAG）方法。

## 项目结构

```
gazerag/
├─ README.md
├─ LICENSE
├─ .gitignore
├─ .gitlab-ci.yml
├─ pyproject.toml
├─ Dockerfile
├─ Makefile
├─ .pre-commit-config.yaml
├─ configs/                 # 实验&检索配置（YAML）
├─ src/                     # 核心源码（按方法分层）
├─ data/                    # 本地挂载占位（不入库）
│  ├─ external/             # 原始压缩包/DUA数据（.gitignore）
│  ├─ interim/              # 中间件产物（热图、tokens）
│  └─ processed/            # 可共享的派生物（不含患者隐私）
├─ notebooks/               # 探索&可视化
├─ scripts/                 # 训练/评测/批处理脚本
├─ experiments/             # 实验记录与结果快照
│  ├─ logs/
│  ├─ runs/                 # 每次run的指标json/表格
│  └─ figures/              # 论文图表
├─ docs/                    # 方法图、论文草图、API文档
└─ ci/                      # CI辅助脚本
```

## 安装

### 基本安装

```bash
make install
```

### 开发环境安装

```bash
make install-dev
```

## 使用方法

```bash
make run
```

## 开发

### 代码格式化

```bash
make format
```

### 代码检查

```bash
make lint
```

### 运行测试

```bash
make test
```

## Docker

### 构建镜像

```bash
make docker-build
```

### 运行容器

```bash
make docker-run
```

## 许可证

MIT License

## 贡献

欢迎提交 Issue 和 Pull Request。




