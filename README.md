# Qwen2.5-Coder-0.5B-Instruct 自演进微调实验

本目录包含完整的自演进微调实验流程，验证了**自演进**和**复杂推理**的有效性。

##  实验目标

通过自演进机制生成高质量训练数据，对 Qwen2.5-Coder-0.5B-Instruct 模型进行微调，验证微调后模型在代码生成任务上的性能提升。

##  实验结果

**微调后在 HumanEval 数据集上的效果提升了 120%** 

这证明了我们的自演进思路和复杂推理机制是有效的，为后续优化整个项目提供了重要参考。

##  核心思路

### 自演进机制
1. **数据生成**：使用大模型（32B）根据指令生成代码
2. **多层验证**：
   - 语法检查：确保代码可编译
   - 逻辑验证：使用中等模型（14B）验证代码是否符合指令逻辑
   - 基本测试：确保函数可正常调用
3. **质量筛选**：只保留通过所有验证的高质量（指令-代码）数据对
4. **模型微调**：使用筛选后的高质量数据对进行 LoRA 微调
5. **效果验证**：在 HumanEval 数据集上对比微调前后的性能

### 复杂推理
通过多模型协作（32B生成 + 14B验证）和多重验证机制，确保生成的数据对具有高质量和逻辑正确性。

##  目录结构

```
testmods/
├── generate_mbpp_dataset.py        # 数据生成脚本（自演进逻辑）
├── finetune.py                      # 模型微调脚本
├── compare_models_evaluation.py    # 模型对比评估脚本
├── requirements.txt                 # Python依赖包
├── qwen2.5-coder-0.5b-finetuned/   # 微调后的模型（LoRA adapter）
├── models                          # 存放本地模型
├── datasets                        #存放测试数据集和mbpp中提取出来的Instruct数据
└── *.log                            # 运行日志文件
```

##  脚本说明

### 1. `generate_mbpp_dataset.py` - 高质量数据生成脚本

**功能**：使用自演进逻辑处理 MBPP 数据集，生成高质量的（指令-代码）微调数据对

**核心流程**：
1. **代码生成**：使用 Qwen2.5-Coder-32B-Instruct API 根据指令生成代码
2. **语法检查**：验证代码语法正确性
3. **逻辑验证**：使用 Qwen2.5-Coder-14B-Instruct API 验证代码是否符合指令逻辑
4. **基本测试**：确保生成的函数可以正常调用
5. **质量筛选**：只保存通过所有验证的数据对

**主要特性**：
- 多模型协作（32B生成 + 14B验证）
- 多重验证机制确保数据质量
- 支持批量并行处理
- 支持断点续传
- 自动生成统计报告

**使用方法**：
```bash
cd testmods
python generate_mbpp_dataset.py [start_index] [max_items]
```

**参数说明**：
- `start_index`: 起始索引（用于断点续传，默认0）
- `max_items`: 最大处理数量（None表示处理全部）

**配置说明**：
- 输入数据集：`./datasets/mbpp_text_only.jsonl`
- 输出目录：`./mbpp_training_data/`
- 批量大小：5（可并行处理数量）

**输出**：
- 单个数据对：`./mbpp_training_data/mbpp_pair_XXXX_YYYYMMDD_HHMMSS.json`
- 汇总数据集：`./mbpp_training_data/mbpp_training_dataset_YYYYMMDD_HHMMSS.jsonl`
- 统计信息：`../mbpp_generation_stats.json`

---

### 2. `finetune.py` - 模型微调脚本

### 1. `finetune.py` - 模型微调脚本

**功能**：使用 LoRA 技术微调 Qwen2.5-Coder-0.5B-Instruct 模型

**主要特性**：
- 使用 LoRA（Low-Rank Adaptation）进行高效微调
- 支持自定义训练参数（学习率、批次大小等）
- 自动保存训练 checkpoint
- 训练过程日志记录

**使用方法**：
```bash
cd testmods
python finetune.py
```

**配置说明**：
- 模型路径：`./models/Qwen2.5-Coder-0.5B-Instruct`
- 数据集路径：`./mbpp_training_data/mbpp_training_dataset_20251210_003810.jsonl`
- 输出目录：`./qwen2.5-coder-0.5b-finetuned`

**输出**：
- 微调后的 LoRA adapter 保存在 `qwen2.5-coder-0.5b-finetuned/`
- 训练日志保存在 `finetune_qwen_YYYYMMDD_HHMMSS.log`

---

### 2. `finetune.py` - 模型微调脚本

**功能**：使用 LoRA 技术微调 Qwen2.5-Coder-0.5B-Instruct 模型

**主要特性**：
- 使用 LoRA（Low-Rank Adaptation）进行高效微调
- 支持自定义训练参数（学习率、批次大小等）
- 自动保存训练 checkpoint
- 训练过程日志记录

**使用方法**：
```bash
cd testmods
python finetune.py
```

**配置说明**：
- 模型路径：`./models/Qwen2.5-Coder-0.5B-Instruct`
- 数据集路径：`./mbpp_training_data/mbpp_training_dataset_YYYYMMDD_HHMMSS.jsonl`
- 输出目录：`./qwen2.5-coder-0.5b-finetuned`

**输出**：
- 微调后的 LoRA adapter 保存在 `qwen2.5-coder-0.5b-finetuned/`
- 训练日志保存在 `finetune_qwen_YYYYMMDD_HHMMSS.log`

---

### 3. `compare_models_evaluation.py` - 模型对比评估脚本

**功能**：对比评估原始模型和微调后模型在 HumanEval 数据集上的表现

**主要特性**：
- 自动检测并加载 LoRA adapter
- 在 HumanEval 数据集上评估两个模型
- 生成详细的对比报告
- 保存评估结果到 JSON 文件

**使用方法**：
```bash
cd testmods
python compare_models_evaluation.py
```

**评估指标**：
- 通过率（Pass Rate）
- 通过任务数
- 错误统计
- 平均处理时间
- 新通过/失败的任务列表

**输出**：
- 日志文件：`model_comparison_YYYYMMDD_HHMMSS.log`
- 结果文件：`model_comparison_results_YYYYMMDD_HHMMSS.json`

---

##  依赖安装

安装所需依赖：
```bash
pip install -r requirements.txt
```

主要依赖包：
- `torch` - PyTorch 深度学习框架
- `transformers` - Hugging Face 模型库
- `peft` - LoRA 微调库
- `datasets` - 数据集处理库
- `accelerate` - 训练加速库
- `requests` - HTTP 请求库（用于 API 调用）

---

##  完整实验流程

### 三步实验流程：

#### 步骤1：生成高质量训练数据
```bash
python generate_mbpp_dataset.py
```
- 使用自演进逻辑处理 MBPP 数据集
- 通过多层验证筛选高质量数据对
- 生成微调数据集：`./mbpp_training_data/mbpp_training_dataset_*.jsonl`

#### 步骤2：微调模型
```bash
python finetune.py
```
- 使用步骤1生成的高质量数据集进行 LoRA 微调
- 训练完成后，模型保存在 `qwen2.5-coder-0.5b-finetuned/`

#### 步骤3：评估对比
```bash
python compare_models_evaluation.py
```
- 在 HumanEval 数据集上对比原始模型和微调后模型的性能
- 生成详细的对比报告，验证微调效果

### 查看结果
- 查看日志文件了解详细过程
- 查看 JSON 结果文件获取评估数据
- **实验结果：微调后效果提升 120%** 

---

##  配置说明

### 数据生成配置（generate_mbpp_dataset.py）

可在文件开头修改：
- `BATCH_SIZE`: 并行处理数量（默认 5）
- `MAX_RETRIES`: API 重试次数（默认 3）
- `MBPP_DATASET_PATH`: 输入数据集路径
- `OUTPUT_DIR`: 输出目录

### 微调配置（finetune.py）

可在 `TrainingConfig` 类中修改：
- `num_epochs`: 训练轮数（默认 3）
- `learning_rate`: 学习率（默认 2e-4）
- `per_device_train_batch_size`: 批次大小（默认 4）
- `lora_r`: LoRA 秩（默认 8）
- `lora_alpha`: LoRA alpha（默认 32）

### 评估配置（compare_models_evaluation.py）

可在文件开头修改：
- `MAX_TASKS`: 限制评估任务数（None 表示全部）
- `EVAL_MAX_TOKENS`: 生成最大 token 数（默认 512）
- `EVAL_TEMPERATURE`: 生成温度（默认 0.7）
- `EVAL_TOP_P`: Top-p 采样（默认 0.9）

---

##  注意事项

1. **路径要求**：
   - 确保原始模型在 `./models/Qwen2.5-Coder-0.5B-Instruct`
   - 确保 MBPP 数据集在 `./datasets/mbpp_text_only.jsonl`
   - 确保 HumanEval 数据集在 `./datasets/human-eval-v2-20210705.jsonl`

2. **API 配置**：
   - `generate_mbpp_dataset.py` 需要配置 Qwen API Key
   - 需要访问 32B 和 14B 模型的 API

3. **GPU 要求**：
   - 建议使用 GPU 进行训练和评估
   - 至少需要 8GB 显存

4. **LoRA Adapter**：
   - 微调后保存的是 adapter，不是完整模型
   - 使用时需要基础模型 + adapter

5. **处理时间**：
   - 数据生成：取决于数据集大小和 API 响应速度
   - 模型微调：约 15-20 分钟（857 个训练样本）
   - HumanEval 评估：可能需要较长时间（164 个任务）
   - 建议耐心等待，某些任务可能耗时较长

---

##  相关文件

- 原始模型：`./models/Qwen2.5-Coder-0.5B-Instruct`
- MBPP 原始数据集：`./datasets/mbpp_text_only.jsonl`
- 生成的训练数据集：`./mbpp_training_data/mbpp_training_dataset_*.jsonl`
- 评估数据集：`./datasets/human-eval-v2-20210705.jsonl`

##  实验验证

本实验成功验证了：

1. **自演进机制的有效性**：
   - 通过多模型协作和多重验证，能够生成高质量的（指令-代码）数据对
   - 筛选机制确保了训练数据的质量

2. **复杂推理的实现**：
   - 32B 模型负责代码生成（复杂推理）
   - 14B 模型负责逻辑验证（质量保证）
   - 语法检查和基本测试确保代码可执行性

3. **微调效果的提升**：
   - 在 HumanEval 数据集上，微调后模型效果提升 **120%**
   - 证明了自演进思路的正确性和有效性

4. **项目优化方向**：
   - 实验验证了思路的正确性
   - 为后续优化整个项目（optimized.py）提供了重要参考
   - 证明了自演进和复杂推理机制可以显著提升模型性能
