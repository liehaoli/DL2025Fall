## 题目一：对话意图识别

深度学习课程期末大作业实验 3。主要包含模型训练/测试脚本、数据分析脚本、通用工具函数（`utils/`）与训练日志。

---

## 1. Notebook 与脚本互转（.ipynb ↔ .py）

为了便于本地调试与命令行运行，可以将 `.ipynb` 转为 `.py`：

```bash
jupyter nbconvert --to script *.ipynb
```

也可以从 `.py` 转回 notebook：

```bash
jupyter nbconvert --to notebook your_filename.py
```

> 建议：如果只想导出更“干净”的纯 Python 文件，也可以使用 `--to python`。

---

## 2. 本地 Paddle + CUDA/cuDNN 环境说明

如果你是在本地 GPU 环境运行 Paddle，可能会遇到 **cuDNN 动态库找不到**（例如 `libcudnn.so` 相关）的报错。

一种常见的处理方式是将虚拟环境中 cuDNN 的库目录加入 `LD_LIBRARY_PATH`，例如：

```bash
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/liliehao/workspace/anaconda3/envs/paddle/lib/python3.10/site-packages/nvidia/cudnn/lib
```

> 提示：上述路径与环境名（`envs/paddle`）、Python 版本（`python3.10`）都可能因人而异，请按你的实际安装位置调整。

---

## 3. 关键文件与目录结构

### 顶层脚本

- `main.py`：训练/测试入口脚本
- `analyze_data.py`：数据分析脚本

### utils/

通用模块与工具代码：

- `utils/data.py`：数据读取/预处理相关
- `utils/models.py`：模型结构定义
- `utils/metric.py`：评估指标计算
- `utils/utils.py`：杂项工具函数

### 训练日志文件

- `record_p5.txt`
- `record_lambda1.txt`
- `record_lambda2.txt`
- `record_lambda5.txt`
- `record_lambda8.txt`
