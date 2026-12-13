# 智能花卉品种识别与养护助手（基于 PyTorch + Flask）

## 1. 项目简介
本项目为深度学习课程期末设计案例，围绕“**真实数据获取 → PyTorch 迁移学习训练 → TensorBoard 过程监控 → Flask 实时推理 → 响应式网页展示**”构建完整的端到端智能视觉应用。系统支持对 **雏菊 (daisy)、蒲公英 (dandelion)、玫瑰 (roses)、向日葵 (sunflowers)、郁金香 (tulips)** 五类常见花卉图像进行实时品种识别，并返回 Top-1 类别、置信度、Top-3 概率分布、推理耗时及花语/光照/浇水/温度养护建议。

## 2. 开源仓库地址
- 平台：GitHub
- 项目地址：https://github.com/Yrot1/flower-recognition-pytorch-
- 仓库可见性：公开（同步记录于 `source_repository.txt`）

## 3. 环境安装方法
- 操作系统：Windows 10 / 11（或 Linux / macOS）
- Python 版本：Python 3.12（推荐 3.10+）
- 硬件要求：普通 CPU 即可完成训练与推理（支持 CUDA GPU 自动加速）

```bash
# 安装项目全部依赖
pip install -r requirements.txt
```

## 4. 数据集获取与清洗划分方法
数据集采用公开的 **TensorFlow Flower Photos** 真实花卉数据集（CC-BY 2.0 授权，原始共 3,670 张，经损坏检查、MD5/dHash 去重清洗后保留 3,663 张，按 70% / 15% / 15% 分层划分为训练集 2,561 张、验证集 547 张、测试集 555 张，零跨集合重复）。

```bash
# 下载、清洗、感知哈希去重并划分数据集（同时生成 dataset_manifest.csv 与 samples/）
python src/prepare_data.py
```

## 5. 模型训练命令
项目设计了 3 组对照实验（`E1` 自建轻量 CNN 基线、`E2` ResNet18 冻结主干、`E3` ResNet18 全量微调 + 数据增强 + 余弦退火），并自动写入 TensorBoard 日志与保存最佳权重 `models/best_model.pth`：

```bash
# 一键依次训练 E1 / E2 / E3 三组实验
python src/train.py --exp all

# 也可单独运行某一组实验
python src/train.py --exp e3
```

## 6. 模型评估与单图推理命令
```bash
# 在独立测试集上评估指标、测算 CPU 单图耗时、生成混淆矩阵与案例图
python src/evaluate.py

# 单张图片命令行实时推理
python src/predict.py --image dataset/demo_test/demo_roses.jpg

# 生成报告所需架构图、数据分布图、样例拼图与 TensorBoard 曲线对比图
python src/generate_figures.py
```

## 7. TensorBoard 启动命令
```bash
tensorboard --logdir runs --port 6006
# 或使用模块方式启动：
python -m tensorboard.main --logdir runs --port 6006
```
启动后浏览器访问：`http://127.0.0.1:6006`

## 8. 前后端系统启动命令

### 方式 A：本地直接运行
```bash
python src/app.py
```

### 方式 B：Docker 容器化部署（推荐）
- 容器工作目录：`/app`
- 容器映射端口：`5000`
- 容器内启动命令：`gunicorn -b 0.0.0.0:5000 --workers 2 --timeout 120 src.app:app`

```bash
# 构建镜像（需先启动 Docker Desktop）
docker build -t flower-classifier:v1 .

# 启动容器
docker run -d --name flower-app -p 5000:5000 flower-classifier:v1
# 或使用 Compose 一键启动：docker compose up -d

# 查看容器状态与日志
docker ps
docker logs flower-app
```

启动后浏览器访问：`http://127.0.0.1:5000`
- 健康检查接口：`GET http://127.0.0.1:5000/health`
- 模型信息接口：`GET http://127.0.0.1:5000/model-info`
- 实时推理接口：`POST http://127.0.0.1:5000/predict`（表单字段 `file`）

## 9. 模型文件说明
- `models/best_model.pth`：最佳实验（E3：ResNet18 全量微调）在验证集 Macro-F1 最优轮次（Epoch 5）保存的 `state_dict` 权重（总参数量 11,179,077）。
- `models/model_config.json`：模型类别顺序、中文映射、养护建议字典、输入尺寸（224×224）、标准化均值方差与版本信息。
- `models/experiments_summary.json`、`models/eval_results.json`：3 组实验完整训练指标与独立测试集评估报告。

## 10. 已知问题与局限
1. 当前仅支持 5 类常见花卉，对于训练集外的花卉（如兰花、康乃馨等）系统将返回最相近类别并在置信度低于 65% 时提示人工复核。
2. 强逆光、严重遮挡或纯花瓣特写可能导致玫瑰与郁金香之间出现少量混淆，后续可通过扩充本地拍摄样本和引入多尺度裁剪进一步提升鲁棒性。
