
"""
微调 qwen2.5-coder-0.5b-instruct 模型并评估脚本
"""

import sys
import json
import logging
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, Dict, List
import os

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f"finetune_qwen_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# 重定向标准输出到日志文件
class LoggerWriter:
    def __init__(self, level):
        self.level = level
    
    def write(self, message):
        if message.strip():
            self.level(message.strip())
    
    def flush(self):
        pass

sys.stdout = LoggerWriter(logger.info)
sys.stderr = LoggerWriter(logger.error)

# 导入库（在脚本中导入，以便捕获所有输出）
try:
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        TrainingArguments,
        Trainer,
        DataCollatorForLanguageModeling,
        BitsAndBytesConfig
    )
    from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
    from datasets import Dataset, load_dataset
    import numpy as np
    from tqdm import tqdm
    import warnings
    warnings.filterwarnings("ignore")
    
    logger.info("所有必要库已成功导入")
except ImportError as e:
    logger.error(f"导入库失败: {e}")
    logger.info("请安装所需库: pip install torch transformers datasets peft trl accelerate")
    sys.exit(1)
    
@dataclass
class TrainingConfig:
    """训练配置"""
    model_name: str = "./models/Qwen2.5-Coder-0.5B-Instruct"
    dataset_path: str = "./mbpp_training_data/mbpp_training_dataset_20251210_003810.jsonl"  # 修改为你的数据集路径
    output_dir: str = "./qwen2.5-coder-0.5b-finetuned"
    
    # 训练参数
    num_epochs: int = 3
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    warmup_steps: int = 100
    weight_decay: float = 0.01
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 100
    save_total_limit: int = 2
    
    # LoRA参数
    use_lora: bool = True
    lora_r: int = 8
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    
    # 量化配置（可选，节省显存）
    use_4bit: bool = False
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_quant_type: str = "nf4"
    
    
def load_and_prepare_data(config: TrainingConfig):
    """加载和准备数据集"""
    logger.info(f"加载数据集: {config.dataset_path}")
    
    try:
        # 读取JSONL格式数据
        data = []
        with open(config.dataset_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        
        logger.info(f"加载了 {len(data)} 个样本")
        
        # 转换格式
        processed_data = []
        for item in data:
            instruction = item.get("instruction", "")
            code = item.get("code", "")
            
            # 创建模型输入格式
            messages = [
                {"role": "system", "content": "You are a helpful AI assistant that writes Python code."},
                {"role": "user", "content": instruction},
                {"role": "assistant", "content": code}
            ]
            
            # 使用Qwen特定的格式
            text = f"<|im_start|>system\n{messages[0]['content']}<|im_end|>\n"
            text += f"<|im_start|>user\n{messages[1]['content']}<|im_end|>\n"
            text += f"<|im_start|>assistant\n{messages[2]['content']}<|im_end|>\n"
            
            processed_data.append({"text": text})
        
        # 创建HuggingFace数据集
        dataset = Dataset.from_list(processed_data)
        
        # 分割训练/验证集
        if len(dataset) > 100:
            split_dataset = dataset.train_test_split(test_size=0.1, seed=42)
            train_dataset = split_dataset["train"]
            eval_dataset = split_dataset["test"]
        else:
            train_dataset = dataset
            eval_dataset = dataset.select(range(min(10, len(dataset))))
        
        logger.info(f"训练集大小: {len(train_dataset)}, 验证集大小: {len(eval_dataset)}")
        
        return train_dataset, eval_dataset
        
    except Exception as e:
        logger.error(f"加载数据集失败: {e}")
        raise

def setup_tokenizer_and_model(config: TrainingConfig):
    """设置tokenizer和模型"""
    logger.info(f"加载模型: {config.model_name}")
    
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        trust_remote_code=True,
        padding_side="right",
        use_fast=True
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 配置量化（如果启用）
    bnb_config = None
    if config.use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=getattr(torch, config.bnb_4bit_compute_dtype),
            bnb_4bit_use_double_quant=True,
        )
    
    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        quantization_config=bnb_config if config.use_4bit else None,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16 if not config.use_4bit else None,
    )
    
    # 准备模型用于k-bit训练
    if config.use_4bit:
        model = prepare_model_for_kbit_training(model)
    
    # 配置LoRA
    if config.use_lora:
        logger.info("配置LoRA适配器")
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.lora_target_modules,
            bias="none",
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()
    
    return tokenizer, model

def train_model(config: TrainingConfig):
    """训练模型"""
    try:
        # 加载数据
        train_dataset, eval_dataset = load_and_prepare_data(config)
        
        # 加载tokenizer和模型
        tokenizer, model = setup_tokenizer_and_model(config)
        
        # 数据预处理函数
        def preprocess_function(examples):
            return tokenizer(
                examples["text"],
                truncation=True,
                max_length=1024,
                padding="max_length",
            )
        
        # 预处理数据
        logger.info("预处理数据...")
        tokenized_train = train_dataset.map(
            preprocess_function,
            batched=True,
            remove_columns=train_dataset.column_names,
        )
        tokenized_eval = eval_dataset.map(
            preprocess_function,
            batched=True,
            remove_columns=eval_dataset.column_names,
        )
        
        # 数据整理器
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False,
        )
        
        # 训练参数
        training_args = TrainingArguments(
            output_dir=config.output_dir,
            num_train_epochs=config.num_epochs,
            per_device_train_batch_size=config.per_device_train_batch_size,
            per_device_eval_batch_size=config.per_device_eval_batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            warmup_steps=config.warmup_steps,
            logging_steps=config.logging_steps,
            save_strategy="steps",
            save_steps=config.save_steps,
            eval_strategy="steps",
            eval_steps=config.eval_steps,
            save_total_limit=config.save_total_limit,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            fp16=True,
            push_to_hub=False,
            report_to="none",  # 禁用wandb，使用日志文件
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        
        # 创建Trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_eval,
            tokenizer=tokenizer,
            data_collator=data_collator,
        )
        
        # 开始训练
        logger.info("开始训练...")
        train_result = trainer.train()
        
        # 保存最终模型
        logger.info("保存模型...")
        trainer.save_model()
        tokenizer.save_pretrained(config.output_dir)
        
        # 保存训练指标
        metrics = train_result.metrics
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()
        
        logger.info(f"训练完成！模型保存在: {config.output_dir}")
        
        return model, tokenizer
        
    except Exception as e:
        logger.error(f"训练过程出错: {e}")
        raise

def main():
    """主函数"""
    logger.info("=" * 60)
    logger.info("开始微调 Qwen2.5-Coder-0.5B-Instruct")
    logger.info("=" * 60)
    
    # 配置
    config = TrainingConfig()
    
    # 检查GPU
    if torch.cuda.is_available():
        logger.info(f"GPU可用: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        logger.warning("未检测到GPU，将在CPU上运行，速度会很慢！")
    
    # 训练模型
    try:
        model, tokenizer = train_model(config)
        
        logger.info("=" * 60)
        logger.info("微调任务完成！")
        logger.info("=" * 60)
        logger.info("提示：使用 compare_models_evaluation.py 脚本进行模型评估和对比")
        
    except KeyboardInterrupt:
        logger.warning("训练被用户中断")
    except Exception as e:
        logger.error(f"主程序出错: {e}")
        sys.exit(1)

if __name__ == "__main__":
    # 创建requirements.txt
    requirements = """torch>=2.0.0
transformers>=4.36.0
datasets>=2.14.0
peft>=0.7.0
trl>=0.7.0
accelerate>=0.24.0
bitsandbytes>=0.41.0
tqdm>=4.66.0
"""
    
    with open("requirements.txt", "w") as f:
        f.write(requirements)
    
    logger.info("已创建 requirements.txt 文件")
    
    # 运行主程序
    main()