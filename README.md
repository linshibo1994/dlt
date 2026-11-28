# 🎯 大乐透智能预测系统

[![python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.8+-orange.svg)](https://tensorflow.org)
[![Vue](https://img.shields.io/badge/Vue-3.x-brightgreen.svg)](https://vuejs.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Production%20Ready-brightgreen.svg)]()

## 📖 项目简介

大乐透智能预测系统是一个基于Python的AI预测平台，集成31种算法，使用2756期真实历史数据进行大乐透号码预测。系统支持命令行和图形界面两种使用方式，提供从基础统计到深度学习的完整预测方案。

### ✨ 核心特色
- **🧠 31种算法** - 涵盖传统统计、马尔可夫链、深度学习、集成学习等
- **📊 真实数据** - 基于2756期历史开奖数据，支持增量更新
- **🔧 灵活配置** - 支持自定义分析期数（50-2756期）和生成注数（1-100注）
- **🎲 多种投注** - 单式、复式、胆拖等投注模式，智能成本控制
- **🚀 智能系统** - 自适应学习、GPU/CPU自动加速、智能缓存
- **⚡ 硬件加速** - 支持GPU加速和多线程并行处理
- **🎯 批量对比** - 批量预测验证，统计分析，Excel报告导出

## 🧠 预测算法体系

### 📊 传统统计算法
- **frequency** - 频率分析：基于历史出现频率的概率分布建模
- **hot_cold** - 冷热号分析：动态温度量化计算和阈值调整
- **missing** - 遗漏值分析：基于回补概率与紧迫度评分（支持增强/传统/自适应三种模式）
- **bayesian** - 贝叶斯分析：完整贝叶斯推理和似然函数计算

### 🔗 马尔可夫链算法
- **markov** - 1阶马尔可夫链：状态转移矩阵和序列生成
- **markov_2nd** - 2阶马尔可夫链：联合状态概率计算
- **consensus_halving** - 交集递减融合：冷热号+一阶马尔可夫+频率+二阶马尔可夫交集提取
- **markov_3rd** - 3阶马尔可夫链：长期依赖性建模
- **adaptive_markov** - 自适应马尔可夫：动态阶数选择
- **adaptive_markov_old** - 旧版自适应马尔可夫：2025年7月版本（提交 6c52593）完整还原，与当前实现完全隔离
- **markov_stationary** - 稳态分布预测：随机系统稳态判定公式（幂迭代求平稳分布 + 判稳诊断）

### 🧠 深度学习算法
- **lstm** - LSTM时序预测：双向LSTM网络和注意力机制
- **transformer** - Transformer预测：多头注意力和位置编码
- **gan** - GAN生成对抗：生成器判别器对抗训练
- **ensemble** - 集成深度学习：多模型智能融合

### 📊 聚类算法
- **clustering** - 聚类预测：基于K-means聚类的智能预测

### ⚡ 增强算法
- **enhanced** - 增强预测：集成多种增强算法的高级预测系统

### 🎯 智能预测算法
- **super** - 超级预测：多算法智能融合系统
- **adaptive** - 自适应预测：基于多臂老虎机的预测器选择
- **nine_models** - 九种数学模型：统计学、概率论综合分析
- **advanced_integration** - 高级集成分析：多维度权重计算
- **mixed_strategy** - 混合策略：保守/激进/平衡策略选择
- **highly_integrated** - 高度集成：全算法融合系统

### 🎲 复式投注算法
- **compound** - 标准复式：指定前区和后区号码数量
- **duplex** - 胆拖投注：胆码+拖码智能投注
- **markov_compound** - 马尔可夫复式：基于马尔可夫链的复式
- **nine_models_compound** - 九模型复式：多算法融合复式

### 🔄 集成学习算法
- **stacking** - Stacking集成：基于元学习器的高级集成
- **adaptive_ensemble** - 自适应集成：动态权重调整
- **ultimate_ensemble** - 终极集成：最高级别集成预测

## 🛠️ 系统架构

### 🏗️ 前后端分离架构 (v2.0)

本系统采用现代前后端分离架构：

```
┌─────────────────────────────────────────────────────────────┐
│                         前端 (Vue 3)                         │
│   ┌─────────┬─────────┬─────────┬─────────┬─────────┐      │
│   │Dashboard│Prediction│ Analysis│ Compare │Settings │      │
│   └────┬────┴────┬────┴────┬────┴────┬────┴────┬────┘      │
│        └─────────┴─────────┴─────────┴─────────┘            │
│                         ↓ Axios                              │
│   ┌─────────────────────────────────────────────────┐       │
│   │               Nginx (端口 80)                    │       │
│   │     静态文件服务 + API 反向代理                  │       │
│   └────────────────────────┬────────────────────────┘       │
└────────────────────────────┼────────────────────────────────┘
                             │ /api/*
┌────────────────────────────┴────────────────────────────────┐
│                     后端 (FastAPI)                           │
│   ┌──────────────────────────────────────────────────┐      │
│   │           REST API (端口 6000)                    │      │
│   │  /api/data/* | /api/predict | /api/analysis/*    │      │
│   └────────────────────────┬─────────────────────────┘      │
│                            ↓                                 │
│   ┌──────────────────────────────────────────────────┐      │
│   │               核心预测引擎                        │      │
│   │  31 种算法 | 数据管理 | 缓存系统 | 分析模块       │      │
│   └──────────────────────────────────────────────────┘      │
└─────────────────────────────────────────────────────────────┘
```

**技术栈：**
| 层级 | 技术 | 说明 |
|------|------|------|
| 前端框架 | Vue 3 + TypeScript | 响应式 UI 框架 |
| 状态管理 | Pinia | Vue 官方状态管理 |
| UI 组件 | Naive UI | 企业级 Vue 组件库 |
| 图表 | ECharts | 数据可视化 |
| 样式 | Tailwind CSS | 原子化 CSS |
| 构建工具 | Vite | 快速构建 |
| 后端框架 | FastAPI | 高性能 Python API |
| 数据验证 | Pydantic | 类型安全 |
| Web 服务器 | Nginx | 反向代理 |

### 📊 核心模块
- **backend/api/server.py** - FastAPI REST API 服务器
- **backend/app/core/** - 核心模块（数据/缓存/日志/任务管理）
- **backend/app/predictors/** - 预测算法模块（31种算法实现）
- **backend/app/analyzers/** - 数据分析模块（统计分析和异常检测）
- **frontend/src/views/** - Vue 页面组件
- **frontend/src/stores/** - Pinia 状态管理
- **frontend/src/api/** - API 接口层

### 💾 智能缓存系统
- **版本控制** - 基于数据内容的版本签名，自动失效机制
- **期数隔离** - 不同期数的分析结果独立缓存
- **双层缓存** - 内存缓存(LRU) + 文件缓存
- **自动管理** - 智能过期检查和LRU淘汰机制

### ⚡ 硬件加速系统
- **智能检测** - 自动检测CPU核心、内存、GPU、CUDA版本
- **多级策略** - GPU优先 → CPU多线程 → CPU单线程
- **优雅降级** - GPU不可用时自动降级，确保稳定运行
- **性能基准** - 实时评估硬件性能，推荐最优配置

## 🔌 REST API 接口

系统提供完整的 REST API，支持前后端分离和第三方集成。

### 接口概览

| 类别 | 接口 | 说明 |
|------|------|------|
| **数据** | `GET /api/data/latest` | 获取最新开奖数据 |
| | `GET /api/data/history` | 获取历史数据（分页） |
| | `GET /api/data/stats` | 获取数据统计信息 |
| **预测** | `GET /api/algorithms` | 获取算法列表 |
| | `POST /api/predict` | 执行预测 |
| | `GET /api/predict/history` | 预测历史记录 |
| **分析** | `POST /api/analysis/frequency` | 频率分析 |
| | `POST /api/analysis/hot-cold` | 冷热号分析 |
| | `POST /api/analysis/trend` | 趋势分析 |
| | `POST /api/analysis/missing` | 遗漏值分析 |
| **对比** | `POST /api/compare` | 批量预测对比 |
| **系统** | `GET /api/system/info` | 系统信息 |
| | `GET /api/system/health` | 健康检查 |

### 接口文档

启动后端服务后访问：
- **Swagger UI**: http://localhost:6000/docs
- **ReDoc**: http://localhost:6000/redoc

### 示例请求

```bash
# 获取最新开奖数据
curl http://localhost:6000/api/data/latest

# 执行预测
curl -X POST http://localhost:6000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"method": "ensemble", "periods": 500, "count": 3}'

# 遗漏预测（增强/传统模式）
curl -X POST http://localhost:6000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"method": "missing", "periods": 1000, "count": 2, "missing_mode": "enhanced"}'

# 频率分析
curl -X POST http://localhost:6000/api/analysis/frequency \
  -H "Content-Type: application/json" \
  -d '{"periods": 100}'
```

## 🎯 大乐透中奖规则 (2019年新规则)

系统采用大乐透2019年新规则，共9个奖级：

| 奖级 | 中奖条件 | 说明 |
|-----|---------|------|
| **一等奖** | 5+2 | 前区5个号码全中 + 后区2个号码全中 |
| **二等奖** | 5+1 | 前区5个号码全中 + 后区2个号码中1个 |
| **三等奖** | 5+0 | 前区5个号码全中 + 后区2个号码全不中 |
| **四等奖** | 4+2 | 前区5个号码中4个 + 后区2个号码全中 |
| **五等奖** | 4+1 | 前区5个号码中4个 + 后区2个号码中1个 |
| **六等奖** | 4+0 或 3+2 | 前区中4个后区不中 或 前区中3个后区全中 |
| **七等奖** | 3+1 | 前区5个号码中3个 + 后区2个号码中1个 |
| **八等奖** | 3+0 或 2+2 | 前区中3个后区不中 或 前区中2个后区全中 |
| **九等奖** | 2+1 或 1+2 或 0+2 | 多种组合的最低中奖等级 |

### 🎲 玩法说明
- **前区**：从01-35号码中选择5个不重复号码
- **后区**：从01-12号码中选择2个不重复号码  
- **投注方式**：支持单式、复式、胆拖等多种投注方式
- **中奖判断**：系统自动对比预测号码与开奖号码，精确判断中奖等级

## 🛠️ 安装与配置

### 📋 系统要求
- **Python** 3.8+ (推荐3.10+)
- **操作系统** Windows 10+、macOS 10.15+、Linux (Ubuntu 18.04+)
- **可选** TensorFlow 2.8+ (深度学习功能)

### ⚡ 快速安装
```bash
# 1. 克隆项目
git clone https://github.com/linshibo1994/dlt.git
cd dlt

# 2. 安装依赖
pip install -r requirements.txt

# 3. 验证安装
python main.py data status
```

### 🔧 技术栈
| 组件 | 技术 | 版本 | 说明 |
|------|------|------|------|
| **核心语言** | Python | 3.8+ | 后端开发语言 |
| **后端框架** | FastAPI | 0.100+ | 高性能 REST API |
| **前端框架** | Vue 3 + TypeScript | 3.x | 响应式 UI 框架 |
| **UI 组件** | Naive UI | 2.x | 企业级组件库 |
| **深度学习** | TensorFlow | 2.8+ | 神经网络框架(可选) |
| **数据处理** | Pandas, NumPy | 1.5+, 1.24+ | 数据科学栈 |
| **机器学习** | Scikit-learn | 1.3+ | 传统ML算法 |
| **数据可视化** | ECharts | 5.x | 交互式图表 |
| **构建工具** | Vite | 5.x | 快速构建 |

## 📖 使用指南

### 🐳 Docker 部署（推荐）

最简单的部署方式，一键启动前后端服务：

```bash
# 1. 克隆项目
git clone https://github.com/linshibo1994/dlt.git
cd dlt

# 2. 启动服务
./deploy.sh start

# 3. 访问应用
# 前端界面: http://localhost
# 后端API: http://localhost:6000/api
# API文档: http://localhost:6000/docs
```

**部署脚本命令：**
```bash
./deploy.sh start    # 启动所有服务
./deploy.sh stop     # 停止所有服务
./deploy.sh restart  # 重启所有服务
./deploy.sh logs     # 查看服务日志
./deploy.sh build    # 重新构建镜像（自动清理废弃镜像）
./deploy.sh status   # 查看服务状态
./deploy.sh clean    # 手动清理 Docker 废弃资源
```

**磁盘清理：**

每次执行 `./deploy.sh build` 时会自动清理废弃的 Docker 镜像和构建缓存。如需手动清理，可使用以下命令：

```bash
# 清理废弃镜像（dangling images，每次重新构建后残留的旧镜像）
docker image prune -f

# 清理构建缓存
docker builder prune -f

# 查看 Docker 磁盘占用详情
docker system df

# 一键清理所有未使用的 Docker 资源（镜像 + 缓存 + 网络）
./deploy.sh clean
```

### 🖥️ 本地开发

**前后端分离开发：**
```bash
# 终端 1：启动后端 API
cd dlt
pip install -r requirements.txt
python -m uvicorn backend.api.server:app --reload --port 6000

# 终端 2：启动前端开发服务器
cd dlt/frontend
npm install
npm run dev
# 访问 http://localhost:3000
```

**旧版 Streamlit GUI（已弃用）：**
```bash
# Streamlit 版本已弃用，请使用 Vue 3 前端
# 原 frontend/streamlit 目录已移除，请使用 frontend/src
```

### 💻 命令行使用

#### 基础语法
```bash
python main.py predict -m <方法名> -p <期数> -c <注数>
```

#### 快速开始示例
```bash
# 基础预测
python main.py predict -m frequency -c 1
python main.py predict -m markov -c 3
python main.py predict -m consensus_halving -p 1000 -c 1
python main.py predict -m bayesian -p 800 -c 2

# 复式投注
python main.py predict -m compound --front-count 8 --back-count 4
python main.py predict -m duplex --front-dan 2 --back-dan 1

# 硬件加速
python main.py predict -m lstm --acceleration gpu
python main.py predict -m markov --acceleration cpu_multi

# 数据管理
python main.py data status
python main.py data update --incremental
python main.py data check --fix

# 分析功能
python main.py analyze --type comprehensive -p 1000
python main.py backtest -m ensemble -t 100
```

### 📊 预测方法列表

#### 基础统计方法 (支持CPU多线程加速 + 复式预测)
- **frequency** - 频率分析：基于历史出现频率的概率分布建模
```bash
# 基础预测
python main.py predict -m frequency -c 1
python main.py predict -m frequency -p 800 -c 3

# CPU多线程加速
python main.py predict -m frequency --acceleration cpu_multi -c 2
python main.py predict -m frequency --acceleration cpu_multi --cpu-threads 8 -c 3

# 复式预测
python main.py predict -m frequency --compound --front-count 8 --back-count 4
python main.py predict -m frequency --compound --front-count 10 --back-count 5 -p 1000
```

- **hot_cold** - 冷热号分析：动态温度量化计算和阈值调整
```bash
# 基础预测
python main.py predict -m hot_cold -c 1
python main.py predict -m hot_cold -p 600 -c 2

# CPU多线程加速
python main.py predict -m hot_cold --acceleration cpu_multi -c 3
python main.py predict -m hot_cold --acceleration cpu_multi --cpu-threads 6 -c 2

# 复式预测
python main.py predict -m hot_cold --compound --front-count 9 --back-count 4
python main.py predict -m hot_cold --compound --front-count 12 --back-count 6 -p 800
```

- **missing** - 遗漏值分析：基于回补概率与紧迫度评分（支持增强/传统/自适应三种模式）
```bash
# 基础预测
python main.py predict -m missing -c 1
python main.py predict -m missing -p 1000 -c 2

# 模式选择
python main.py predict -m missing --missing-mode enhanced -p 1000 -c 2
python main.py predict -m missing --missing-mode legacy -p 1000 -c 2
python main.py predict -m missing --missing-mode auto -p 300 -c 2

# 自动加速
python main.py predict -m missing --acceleration auto -c 3
python main.py predict -m missing --acceleration cpu_multi -c 2

# 复式预测
python main.py predict -m missing --compound --front-count 8 --back-count 3
python main.py predict -m missing --compound --front-count 11 --back-count 5 -p 1200
```

**遗漏预测配置（`config/prediction.yaml`）**
```yaml
prediction_methods:
  statistical:
    missing:
      mode: "enhanced"
      weight_strategy: "auto"
      pred_weight_factor: 0.5
      urgency_weight_factor: 0.5
      weight_floor: 1.0e-6
      dedupe: true
      extreme_front_ratio: 0.10
      extreme_back_ratio: 0.15
      mid_front_ratio: [0.05, 0.15]
      mid_back_ratio: [0.08, 0.20]
      adaptive_weights:
        enabled: true
        min_periods: 200
        max_periods: 1200
        pred_weight_range: [0.20, 0.90]
        urgency_weight_range: [0.20, 0.90]
        strategy_short: "linear"
        strategy_long: "log"
        thresholds:
          extreme_front_range: [0.18, 0.05]
          extreme_back_range: [0.28, 0.10]
          mid_front_range_low: [0.10, 0.02]
          mid_front_range_high: [0.26, 0.08]
          mid_back_range_low: [0.14, 0.04]
          mid_back_range_high: [0.30, 0.12]
        concentration_penalty:
          enabled: true
          max_adjacent_pairs_front: 2
          max_consecutive_run_front: 2
          min_span_front: 12
          sum_front_range: [60, 125]
          sum_back_range: [5, 20]
          max_resample: 12
          weights:
            adjacent_pairs: 1.0
            consecutive_run: 1.5
            span: 1.0
            sum: 1.0
```

- **bayesian** - 贝叶斯分析：完整贝叶斯推理和似然函数计算
```bash
# 基础预测
python main.py predict -m bayesian -c 1
python main.py predict -m bayesian -p 500 -c 3

# CPU多线程加速
python main.py predict -m bayesian --acceleration cpu_multi -c 2
python main.py predict -m bayesian --acceleration cpu_multi --cpu-threads 4 -c 3

# 复式预测
python main.py predict -m bayesian --compound --front-count 10 --back-count 4
python main.py predict -m bayesian --compound --front-count 13 --back-count 6 -p 600
```

#### 马尔可夫链方法 (支持CPU多线程加速 + 复式预测)
- **markov** - 1阶马尔可夫链：状态转移矩阵和序列生成
```bash
# 基础预测
python main.py predict -m markov -c 1
python main.py predict -m markov -p 800 -c 3

# CPU多线程加速
python main.py predict -m markov --acceleration cpu_multi -c 2
python main.py predict -m markov --acceleration cpu_multi --cpu-threads 8 -c 4

# 复式预测
python main.py predict -m markov --compound --front-count 8 --back-count 4
python main.py predict -m markov --compound --front-count 12 --back-count 5 -p 1000
```

**马尔可夫预测配置（`config/prediction.yaml`）**
```yaml
prediction_methods:
  traditional_ml:
    markov:
      supports_compound: true
      max_order: 3
      parallel_jobs: -1
      smoothing_alpha: 0.05
      global_mix: 0.15
      force_dense: true
      decay_enabled: true
      decay_half_life: 200
      decay_min_weight: 0.2
      posterior_mix: 0.15
```

- **markov_2nd** - 2阶马尔可夫链：联合状态概率计算
```bash
# 基础预测
python main.py predict -m markov_2nd -c 1
python main.py predict -m markov_2nd -p 600 -c 2

# CPU多线程加速
python main.py predict -m markov_2nd --acceleration cpu_multi -c 3
python main.py predict -m markov_2nd --acceleration cpu_multi --cpu-threads 6 -c 2

# 复式预测
python main.py predict -m markov_2nd --compound --front-count 9 --back-count 4
python main.py predict -m markov_2nd --compound --front-count 11 --back-count 6 -p 800
```

- **markov_3rd** - 3阶马尔可夫链：长期依赖性建模
```bash
# 基础预测
python main.py predict -m markov_3rd -c 1
python main.py predict -m markov_3rd -p 1000 -c 3

# 自动加速
python main.py predict -m markov_3rd --acceleration auto -c 2
python main.py predict -m markov_3rd --acceleration cpu_multi -c 3

# 复式预测
python main.py predict -m markov_3rd --compound --front-count 10 --back-count 4
python main.py predict -m markov_3rd --compound --front-count 14 --back-count 5 -p 1200
```

- **adaptive_markov** - 自适应马尔可夫：动态阶数选择
```bash
# 基础预测
python main.py predict -m adaptive_markov -c 1
python main.py predict -m adaptive_markov -p 500 -c 2

# CPU多线程加速
python main.py predict -m adaptive_markov --acceleration cpu_multi -c 3
python main.py predict -m adaptive_markov --acceleration cpu_multi --cpu-threads 4 -c 2

# 复式预测
python main.py predict -m adaptive_markov --compound --front-count 8 --back-count 3
python main.py predict -m adaptive_markov --compound --front-count 13 --back-count 6 -p 700
```

- **adaptive_markov_old** - 旧版自适应马尔可夫：2025年7月版本（提交 6c52593）完整还原
```bash
# 基础预测
python main.py predict -m adaptive_markov_old -c 1
python main.py predict -m adaptive_markov_old -p 500 -c 2

# 指定分析期数与注数
python main.py predict -m adaptive_markov_old -p 1000 -c 3
python main.py predict -m adaptive_markov_old -p 800 -c 5
```

说明：
- 该方法还原旧版一至三阶分析、四种选号策略和三因子阶数权重融合，使用 `adaptive_markov_old_` 独立缓存前缀，与当前 `adaptive_markov` 互不影响
- 仅支持 `-c/--count` 和 `-p/--periods` 两个参数，`--acceleration` 与 `--compound` 对该方法无专用实现
- 用于新旧算法效果对比，日常预测建议使用 `adaptive_markov`

- **markov_stationary** - 稳态分布预测：随机系统稳态判定公式（幂迭代求 pi = pi@P）
```bash
# 基础预测
python main.py predict -m markov_stationary -c 1
python main.py predict -m markov_stationary -p 500 -c 2

# 更多历史期数
python main.py predict -m markov_stationary -p 1000 -c 3
```

实际输出示例（`-p 500 -c 2`，含系统初始化日志之外的完整结果）：
```
[INFO] 开始markov_stationary预测 (分析期数: 500, 生成注数: 2)...
[INFO] 稳态判定诊断:
  前区: 幂迭代6次 收敛, |λ2|=0.0237, 谱隙=0.9763, 松弛时间~1步
  前区: 当前期分布与稳态总变差距离=0.8560
  后区: 幂迭代8次 收敛, |λ2|=0.0538, 谱隙=0.9462, 松弛时间~1步
  后区: 当前期分布与稳态总变差距离=0.8321
  前区稳态前五: 03(0.031) 26(0.031) 10(0.031) 12(0.030) 09(0.030)
  后区稳态前二: 05(0.092) 01(0.089)
[OK] 预测完成!

[INFO] 预测结果:
  第 1 注: 03 09 10 12 26 + 01 05 (方法: markov_stationary, 置信度: 0.500)
  第 2 注: 03 06 10 12 14 + 07 09 (方法: markov_stationary, 置信度: 0.500)
```

判稳诊断字段说明：
- **幂迭代N次 收敛/未收敛(近似解)**：求解 pi = pi@P 所需迭代数与收敛状态
- **|λ2|**（次大特征值模长 SLEM）：越接近 1 表示混合越慢、周期性越强；接近 0 表示一步混合
- **谱隙**：1 - |λ2|，越大收敛越快
- **松弛时间**：1 / 谱隙，粗略刻画偏离稳态后回归稳态的步数
- **当前期分布与稳态总变差距离**：最新一期号码分布偏离稳态的程度（取值 0-1）
- **前区稳态前五 / 后区稳态前二**：按稳态占比排序的热门号码（括号内为稳态概率）

说明：
- 对转移矩阵做幂迭代求解平稳分布，按稳态占比排序选号，并输出上述判稳诊断
- 多注时（`-c > 1`）在稳态排名靠前的候选池中随机抽取，保证注间多样性
- 稳态刻画的是转移结构的长期性质，不构成对下一期开奖的预测；实测稳态分布趋近均匀（前区每号约 0.031，接近 1/35），谱分析印证了开奖的随机性
- `--compound` 对该方法无专用实现（会落入通用复式分支）

- **consensus_halving** - 交集递减融合：四算法交集提取 + 期数对半递减 + 高频补齐
```bash
# 基础预测
python main.py predict -m consensus_halving -p 1000 -c 1

# 多注预测
python main.py predict -m consensus_halving -p 800 -c 3
```

#### 深度学习方法 (支持GPU加速 + 复式预测)
- **lstm** - LSTM时序预测：双向LSTM网络和注意力机制
```bash
# 基础预测
python main.py predict -m lstm -c 1
python main.py predict -m lstm -p 1000 -c 2

# GPU加速
python main.py predict -m lstm --acceleration gpu -c 3
python main.py predict -m lstm --acceleration auto -c 2

# GPU CUDA加速
python main.py predict -m lstm --acceleration gpu_cuda --mixed-precision -c 2
python main.py predict -m lstm --acceleration gpu --gpu-memory-limit 4 -c 3

# 复式预测
python main.py predict -m lstm --compound --front-count 8 --back-count 4
python main.py predict -m lstm --compound --front-count 12 --back-count 5 --acceleration gpu -p 1500
```

- **transformer** - Transformer预测：多头注意力和位置编码
```bash
# 基础预测
python main.py predict -m transformer -c 1
python main.py predict -m transformer -p 800 -c 2

# GPU CUDA加速
python main.py predict -m transformer --acceleration gpu_cuda -c 3
python main.py predict -m transformer --acceleration gpu --mixed-precision -c 2

# GPU优化
python main.py predict -m transformer --acceleration gpu --gpu-device 0 -c 2
python main.py predict -m transformer --acceleration gpu --gpu-memory-limit 6 -c 3

# 复式预测
python main.py predict -m transformer --compound --front-count 9 --back-count 4
python main.py predict -m transformer --compound --front-count 11 --back-count 6 --acceleration gpu -p 1000
```

- **gan** - GAN生成对抗：生成器判别器对抗训练
```bash
# 基础预测
python main.py predict -m gan -c 1
python main.py predict -m gan -p 600 -c 2

# GPU加速
python main.py predict -m gan --acceleration gpu -c 3
python main.py predict -m gan --acceleration auto -c 2

# GPU混合精度
python main.py predict -m gan --acceleration gpu_cuda --mixed-precision -c 2
python main.py predict -m gan --acceleration gpu --gpu-memory-limit 8 -c 3

# 复式预测
python main.py predict -m gan --compound --front-count 10 --back-count 4
python main.py predict -m gan --compound --front-count 13 --back-count 5 --acceleration gpu -p 800
```

- **ensemble** - 集成深度学习：多模型智能融合
```bash
# 基础预测
python main.py predict -m ensemble -c 1
python main.py predict -m ensemble -p 1200 -c 3

# 自动加速
python main.py predict -m ensemble --acceleration auto -c 2
python main.py predict -m ensemble --acceleration gpu -c 3

# 复式预测
python main.py predict -m ensemble --compound --front-count 8 --back-count 4
python main.py predict -m ensemble --compound --front-count 15 --back-count 6 --acceleration auto -p 1000
```

#### 聚类算法方法 (支持自动加速 + 复式预测)
- **clustering** - 聚类预测：基于K-means聚类的智能预测
```bash
# 基础预测
python main.py predict -m clustering -c 1
python main.py predict -m clustering -p 800 -c 2

# 自动加速
python main.py predict -m clustering --acceleration auto -c 3
python main.py predict -m clustering --acceleration cpu_multi -c 2

# 复式预测
python main.py predict -m clustering --compound --front-count 9 --back-count 4
python main.py predict -m clustering --compound --front-count 12 --back-count 5 --acceleration auto -p 1000
```

#### 增强预测方法 (支持GPU加速 + 复式预测)  
- **enhanced** - 增强预测：集成多种增强算法的高级预测系统
```bash
# 基础预测
python main.py predict -m enhanced -c 1
python main.py predict -m enhanced -p 1000 -c 2

# GPU加速
python main.py predict -m enhanced --acceleration gpu -c 3
python main.py predict -m enhanced --acceleration auto -c 2

# 复式预测
python main.py predict -m enhanced --compound --front-count 10 --back-count 4
python main.py predict -m enhanced --compound --front-count 13 --back-count 6 --acceleration gpu -p 1200
```

#### 智能预测方法 (支持自动加速 + 复式预测)
- **super** - 超级预测：多算法智能融合系统
```bash
# 基础预测
python main.py predict -m super -c 1
python main.py predict -m super -p 1000 -c 3

# 自动加速
python main.py predict -m super --acceleration auto -c 2
python main.py predict -m super --acceleration cpu_multi -c 3

# 复式预测
python main.py predict -m super --compound --front-count 10 --back-count 4
python main.py predict -m super --compound --front-count 14 --back-count 6 --acceleration auto -p 1500
```

- **adaptive** - 自适应预测：基于多臂老虎机的预测器选择
```bash
# 基础预测
python main.py predict -m adaptive -c 1
python main.py predict -m adaptive -p 800 -c 2

# 自动加速
python main.py predict -m adaptive --acceleration auto -c 3
python main.py predict -m adaptive --acceleration cpu_multi -c 2

# 复式预测
python main.py predict -m adaptive --compound --front-count 9 --back-count 4
python main.py predict -m adaptive --compound --front-count 12 --back-count 5 --acceleration auto -p 1200
```

- **nine_models** - 九种数学模型：统计学、概率论综合分析
```bash
# 基础预测
python main.py predict -m nine_models -c 1
python main.py predict -m nine_models -p 600 -c 3

# CPU多线程加速
python main.py predict -m nine_models --acceleration cpu_multi -c 2
python main.py predict -m nine_models --acceleration cpu_multi --cpu-threads 6 -c 3

# 复式预测
python main.py predict -m nine_models --compound --front-count 8 --back-count 4
python main.py predict -m nine_models --compound --front-count 11 --back-count 6 --acceleration cpu_multi -p 800
```

- **advanced_integration** - 高级集成分析：多维度权重计算
```bash
# 基础预测
python main.py predict -m advanced_integration -c 1
python main.py predict -m advanced_integration -p 1000 -c 2

# 自动加速
python main.py predict -m advanced_integration --acceleration auto -c 3
python main.py predict -m advanced_integration --acceleration cpu_multi -c 2

# 复式预测
python main.py predict -m advanced_integration --compound --front-count 10 --back-count 4
python main.py predict -m advanced_integration --compound --front-count 13 --back-count 5 --acceleration auto -p 1200
```

- **mixed_strategy** - 混合策略：保守/激进/平衡策略选择
```bash
# 基础预测
python main.py predict -m mixed_strategy -c 1
python main.py predict -m mixed_strategy -p 500 -c 3

# 自动加速
python main.py predict -m mixed_strategy --acceleration auto -c 2
python main.py predict -m mixed_strategy --acceleration cpu_multi -c 3

# 复式预测
python main.py predict -m mixed_strategy --compound --front-count 9 --back-count 4
python main.py predict -m mixed_strategy --compound --front-count 14 --back-count 6 --acceleration auto -p 700
```

- **highly_integrated** - 高度集成：全算法融合系统
```bash
# 基础预测
python main.py predict -m highly_integrated -c 1
python main.py predict -m highly_integrated -p 1500 -c 2

# 自动加速
python main.py predict -m highly_integrated --acceleration auto -c 3
python main.py predict -m highly_integrated --acceleration cpu_multi -c 2

# 复式预测
python main.py predict -m highly_integrated --compound --front-count 12 --back-count 5
python main.py predict -m highly_integrated --compound --front-count 15 --back-count 6 --acceleration auto -p 1800
```

#### 复式投注方法 (原生复式支持 + 自动加速)
- **compound** - 标准复式：指定前区和后区号码数量
```bash
# 标准复式预测
python main.py predict -m compound --front-count 8 --back-count 4
python main.py predict -m compound --front-count 10 --back-count 5 -p 1000

# 大复式预测
python main.py predict -m compound --front-count 12 --back-count 6
python main.py predict -m compound --front-count 15 --back-count 8 -p 1500

# 自动加速复式
python main.py predict -m compound --front-count 9 --back-count 4 --acceleration auto
python main.py predict -m compound --front-count 13 --back-count 7 --acceleration cpu_multi
```

- **duplex** - 胆拖投注：胆码+拖码智能投注
```bash
# 胆拖投注
python main.py predict -m duplex --front-dan 2 --back-dan 1
python main.py predict -m duplex --front-dan 3 --back-dan 1 --front-tuo 8 -p 800

# 高级胆拖
python main.py predict -m duplex --front-dan 2 --back-dan 2 --front-tuo 10
python main.py predict -m duplex --front-dan 4 --back-dan 1 --front-tuo 12 -p 1200

# 自动加速胆拖
python main.py predict -m duplex --front-dan 2 --back-dan 1 --acceleration auto
python main.py predict -m duplex --front-dan 3 --back-dan 2 --acceleration cpu_multi
```

- **markov_compound** - 马尔可夫复式：基于马尔可夫链的复式
```bash
# 马尔可夫复式
python main.py predict -m markov_compound --front-count 8 --back-count 4
python main.py predict -m markov_compound --front-count 10 --back-count 5 -p 1000

# CPU多线程加速
python main.py predict -m markov_compound --front-count 9 --back-count 4 --acceleration cpu_multi
python main.py predict -m markov_compound --front-count 12 --back-count 6 --acceleration cpu_multi --cpu-threads 8
```

- **nine_models_compound** - 九模型复式：多算法融合复式
```bash
# 九模型复式
python main.py predict -m nine_models_compound --front-count 8 --back-count 4
python main.py predict -m nine_models_compound --front-count 11 --back-count 5 -p 800

# CPU多线程加速
python main.py predict -m nine_models_compound --front-count 9 --back-count 4 --acceleration cpu_multi
python main.py predict -m nine_models_compound --front-count 13 --back-count 6 --acceleration cpu_multi --cpu-threads 6
```

#### 集成学习方法 (支持自动加速 + 复式预测)
- **stacking** - Stacking集成：基于元学习器的高级集成
```bash
# 基础预测
python main.py predict -m stacking -c 1
python main.py predict -m stacking -p 1000 -c 2

# 自动加速
python main.py predict -m stacking --acceleration auto -c 3
python main.py predict -m stacking --acceleration cpu_multi -c 2

# 复式预测
python main.py predict -m stacking --compound --front-count 10 --back-count 4
python main.py predict -m stacking --compound --front-count 14 --back-count 6 --acceleration auto -p 1200
```

- **adaptive_ensemble** - 自适应集成：动态权重调整
```bash
# 基础预测
python main.py predict -m adaptive_ensemble -c 1
python main.py predict -m adaptive_ensemble -p 800 -c 3

# 自动加速
python main.py predict -m adaptive_ensemble --acceleration auto -c 2
python main.py predict -m adaptive_ensemble --acceleration cpu_multi -c 3

# 复式预测
python main.py predict -m adaptive_ensemble --compound --front-count 9 --back-count 4
python main.py predict -m adaptive_ensemble --compound --front-count 12 --back-count 5 --acceleration auto -p 1000
```

- **ultimate_ensemble** - 终极集成：最高级别集成预测
```bash
# 基础预测
python main.py predict -m ultimate_ensemble -c 1
python main.py predict -m ultimate_ensemble -p 1500 -c 2

# 自动加速
python main.py predict -m ultimate_ensemble --acceleration auto -c 3
python main.py predict -m ultimate_ensemble --acceleration cpu_multi -c 2

# 复式预测
python main.py predict -m ultimate_ensemble --compound --front-count 11 --back-count 5
python main.py predict -m ultimate_ensemble --compound --front-count 15 --back-count 7 --acceleration auto -p 1800
```

### 🔧 常用参数说明

#### 基础参数
- `-m, --method` - 预测方法（必需）
- `-p, --periods` - 分析期数 (50-2756，默认500)
- `-c, --count` - 预测注数 (1-100，默认1)
- `--save` - 保存结果到文件

#### 硬件加速参数
- `--acceleration` - 加速模式 (auto/gpu/cpu_multi/gpu_cuda)
- `--cpu-threads` - CPU线程数 (-1表示所有核心)
- `--gpu-device` - GPU设备ID (0-7)
- `--gpu-memory-limit` - GPU内存限制 (GB)
- `--mixed-precision` - 启用混合精度训练
- `--batch-size-multiplier` - 批次大小倍数 (默认1.0)
- `--benchmark-hardware` - 运行硬件基准测试
- `--fallback-enabled` - 启用优雅降级 (默认true)

#### 训练优化参数
- `--auto-epochs` - 启用智能训练轮数
- `--min-epochs` - 最小训练轮数 (默认10)
- `--max-epochs` - 最大训练轮数 (默认1000)
- `--performance-mode` - 性能模式 (low/medium/high)
- `--training-intensity` - 训练强度倍数 (默认1.0)

#### 复式预测参数
- `--compound` - 启用复式预测
- `--front-count` - 前区号码数量 (6-15，默认8)
- `--back-count` - 后区号码数量 (3-12，默认4)
- `--front-dan` - 前区胆码数量 (1-5，默认2)
- `--back-dan` - 后区胆码数量 (1-2，默认1)  
- `--front-tuo` - 前区拖码数量 (默认6)
- `--back-tuo` - 后区拖码数量 (默认4)
- `--max-cost` - 最大投注成本 (默认10000元)
- `--min-confidence` - 最小置信度阈值 (默认0.5)

## 🎯 批量预测对比功能

批量预测对比功能支持对同一期号进行多次预测并与实际开奖结果比对，统计分析算法的稳定性和中奖概率。

### ✨ 核心功能
- **批量预测** - 对指定期号进行多次重复预测（5-10000次）
- **中奖判定** - 自动识别9个等级的中奖情况
- **统计分析** - 计算中奖率、各等级概率、执行时间等指标  
- **Excel导出** - 生成包含详细统计的专业报告
- **GUI集成** - 图形界面中提供完整的批量对比功能

### 🚀 使用示例
```bash
# 基础语法
python main.py compare --issue <期号> -m <方法> -p <期数> -t <次数>

# 使用示例
python main.py compare --issue 25104 -m markov -p 100 -t 50
python main.py compare --issue 25103 -m frequency -p 200 -t 30
python main.py compare --issue 25103 -m frequency -p 150 -t 60 --export
```

## 概率基线选号与无泄漏评估

该功能提供可复现的均匀随机基线和 Dirichlet 平滑频率基线。下一期选号使用最新的已知历史数据；滚动评估对每个目标期只使用其之前的数据，避免未来数据泄漏。

### 下一期基线选号

```bash
# Dirichlet 平滑频率基线，使用最新 500 期生成 5 注
python main.py predict -m dirichlet -p 500 -c 5 --seed 42 --alpha 1.0

# 均匀随机基线
python main.py predict -m uniform -p 500 -c 5 --seed 42

# 输出纯 JSON
python main.py predict -m dirichlet -p 500 -c 5 --seed 42 --json-output
```

### 无泄漏滚动评估

```bash
python main.py evaluate walk-forward --methods uniform,dirichlet --draws 10 --periods 500 --count 3 --seed 42
```

- `--method`：选号方法，支持 `uniform`、`dirichlet`。
- `--methods`：滚动评估的方法列表，以逗号分隔。
- `--periods`：每次使用的历史训练期数。
- `--draws`：滚动评估的目标期数。
- `--count`：每个目标期或下一期生成的注数，范围 1-100。
- `--seed`：随机种子；参数相同时结果可复现。
- `--alpha`：Dirichlet 平滑系数，必须为可计算的有限正数。
- `--json-output`：输出可直接解析的 JSON。

滚动结果中的 `2+1` 表示前区命中 2 个、后区命中 1 个。结果只报告命中组合，不映射奖级，因为历史数据跨越 2019 年九奖级和 2026 年七奖级规则。概率基线仅用于选号演示和历史比较，不代表未来中奖概率。

## 🖥️ 图形用户界面 (Vue 3)

### 🚀 启动方式

**Docker 部署（推荐）：**
```bash
./deploy.sh start
# 访问 http://localhost
```

**本地开发：**
```bash
# 终端 1: 后端
python -m uvicorn backend.api.server:app --reload --port 6000

# 终端 2: 前端
cd frontend && npm run dev
# 访问 http://localhost:3000
```

### 📱 界面功能
| 页面 | 功能说明 |
|------|----------|
| **Dashboard** | 系统概览、最新开奖、快速预测入口 |
| **Prediction** | 28 种预测算法、复式投注、一键复制、成本计算 |
| **Analysis** | 频率分析、冷热号、遗漏值、趋势图表 |
| **Compare** | 批量预测对比、中奖统计、Excel 导出 |
| **Settings** | 主题切换、语言设置、系统配置 |

### 🎨 设计风格
- **Cyberpunk + Glassmorphism** 现代设计
- **响应式布局** 适配桌面和移动设备
- **深色主题** 护眼舒适
- **流畅动画** 优质用户体验

## 📊 数据管理

### 基础命令
```bash
# 查看数据状态
python main.py data status

# 更新数据
python main.py data update                    # 全量更新
python main.py data update --incremental      # 增量更新

# 获取最新开奖结果
python main.py data latest

# 数据完整性检查
python main.py data check                     # 基础检查
python main.py data check --fix               # 自动修复
```

### 高级分析
```bash
# 统计分析
python main.py analyze --type basic -p 1000
python main.py analyze --type comprehensive -p 800

# 性能回测
python main.py backtest -m ensemble -t 100
```

## 🎓 自适应学习

```bash
# 学习算法
python main.py learn --algorithm ucb1 -t 1000
python main.py learn --algorithm thompson_sampling -t 800

# 智能预测（基于学习结果）
python main.py smart -p 1000
python main.py smart --compound --front-count 10 --back-count 4
```

## ⚡ 性能优化

### GPU加速
```bash
# 自动选择最优加速模式
python main.py predict -m lstm --acceleration auto

# 使用GPU加速
python main.py predict -m transformer --acceleration gpu

# 使用CPU多线程
python main.py predict -m markov --acceleration cpu_multi
```

### 缓存管理
```bash
# 查看缓存状态
python main.py system cache status

# 缓存清理
python main.py system cache clear
python main.py system cache refresh
```

## 🔧 常见问题与解决方案

### ⚡ GPU相关问题
```bash
# 问题：GPU检测不到
# 解决：运行诊断
python backend/app/utils/system_check.py

# 问题：GPU内存不足
# 解决：使用CPU多线程模式
python main.py predict -m lstm --acceleration cpu_multi
```

### 🐛 常见错误
```bash
# 模型加载失败
# 解决：删除旧模型文件，重新训练
rm -rf artifacts/models/
python main.py predict -m lstm

# 依赖包问题
# 解决：重新安装依赖
pip install -r requirements.txt

# 数据完整性问题
# 解决：检查和修复数据
python main.py data check --fix
```

### 📊 性能优化建议
1. **使用自动加速模式**：`--acceleration auto`
2. **适当调整期数**：期数越多训练时间越长
3. **启用缓存**：重复预测会自动使用缓存
4. **GPU内存管理**：大模型建议使用混合精度训练

## 📞 联系方式

- **GitHub**: [https://github.com/linshibo1994/dlt](https://github.com/linshibo1994/dlt)
- **问题反馈**: 通过GitHub Issues提交

## 📄 许可证

本项目采用MIT许可证 - 详情请参阅[LICENSE](LICENSE)文件。

## ⚠️ 免责声明

本系统仅供学习和研究使用，不构成任何投资建议。彩票投注有风险，请理性参与。

---

**🎯 开始您的智能预测之旅！**

🏆 **项目状态**: ✅ 生产就绪 | 🧠 AI驱动 | 📊 数据驱动 | 🚀 高性能优化 | 🎯 批量验证
