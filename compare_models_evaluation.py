# 对比评估微调前后的模型
import json
import os
import sys
import re
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datetime import datetime
from typing import Dict, List, Tuple

# ====== 配置 ======
# 模型路径（脚本在testmods目录下，使用相对路径）
ORIGINAL_MODEL_PATH = "../models/Qwen2.5-Coder-0.5B-Instruct"
FINE_TUNED_MODEL_PATH = "./qwen2.5-coder-0.5b-finetuned"  # LoRA adapter路径（当前目录下）

# 数据集路径
HUMANEVAL_DATASET_PATH = "../datasets/human-eval-v2-20210705.jsonl"

# 输出路径
LOG_FILE = f"./model_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
RESULTS_FILE = f"./model_comparison_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

# 评估配置
EVAL_MAX_TOKENS = 512
EVAL_TEMPERATURE = 0.7
EVAL_TOP_P = 0.9
MAX_TASKS = None  # None表示评估所有任务，或设置数字限制任务数

# ====== 日志重定向 ======
class Tee:
    """同时输出到控制台和文件"""
    def __init__(self, *files):
        self.files = files
    
    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()
    
    def flush(self):
        for f in self.files:
            f.flush()

# 设置日志输出
log_file = open(LOG_FILE, 'w', encoding='utf-8')
original_stdout = sys.stdout
original_stderr = sys.stderr
sys.stdout = Tee(original_stdout, log_file)
sys.stderr = Tee(original_stderr, log_file)

def log(message):
    """记录日志"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")

# ====== 模型加载 ======
def load_model(model_path: str, model_name: str = "模型", base_model_path: str = None):
    """
    加载模型和分词器
    如果检测到LoRA adapter，会加载基础模型并应用adapter
    """
    log(f"\n{'='*60}")
    log(f"加载{model_name}: {model_path}")
    log(f"{'='*60}")
    
    if not os.path.exists(model_path):
        log(f"错误：模型路径不存在: {model_path}")
        return None, None, None
    
    try:
        # 检查是否是LoRA adapter（检查是否有adapter_config.json）
        adapter_config_path = os.path.join(model_path, "adapter_config.json")
        is_lora = os.path.exists(adapter_config_path)
        
        if is_lora:
            log("检测到LoRA adapter，将加载基础模型并应用adapter")
            if base_model_path is None:
                base_model_path = ORIGINAL_MODEL_PATH
            log(f"基础模型路径: {base_model_path}")
            
            # 加载基础模型
            from peft import PeftModel
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_path,
                local_files_only=True,
                dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                low_cpu_mem_usage=True,
                trust_remote_code=True
            )
            
            # 加载LoRA adapter
            model = PeftModel.from_pretrained(base_model, model_path)
            model = model.merge_and_unload()  # 合并adapter到基础模型
            
            # 加载分词器（从adapter目录或基础模型目录）
            if os.path.exists(os.path.join(model_path, "tokenizer_config.json")):
                tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            else:
                tokenizer = AutoTokenizer.from_pretrained(base_model_path, local_files_only=True)
        else:
            # 加载完整模型
            tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                local_files_only=True,
                dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                low_cpu_mem_usage=True,
                trust_remote_code=True
            )
        
        # 确保tokenizer的pad_token设置正确
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        
        # 确定设备
        device = "cuda" if torch.cuda.is_available() else "cpu"
        log(f"使用设备: {device}")
        
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            log(f"GPU: {gpu_name}, 显存: {gpu_memory:.2f} GB")
        
        model = model.to(device)
        model.eval()
        
        log(f"{model_name}加载完成")
        return model, tokenizer, device
        
    except ImportError as e:
        if "peft" in str(e):
            log("错误：检测到LoRA adapter但未安装peft库")
            log("请安装: pip install peft")
        else:
            log(f"导入错误：{str(e)}")
        return None, None, None
    except Exception as e:
        log(f"加载{model_name}时出错：{str(e)}")
        import traceback
        log(traceback.format_exc())
        return None, None, None

# ====== 评估函数 ======
def extract_function_code(generated_text: str, entry_point: str) -> str:
    """从生成的文本中提取函数代码"""
    text = generated_text.strip()
    
    # 方式1: 查找完整的函数定义
    pattern = rf'def\s+{re.escape(entry_point)}\s*\([^)]*\)\s*:.*?(?=\n\ndef\s+|\nclass\s+|$)'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(0).strip()
    
    # 方式2: 基于缩进提取函数体
    if f"def {entry_point}" in text:
        lines = text.split('\n')
        start_idx = -1
        for i, line in enumerate(lines):
            if f"def {entry_point}" in line:
                start_idx = i
                break
        
        if start_idx >= 0:
            result = [lines[start_idx]]
            base_indent = len(lines[start_idx]) - len(lines[start_idx].lstrip())
            
            for i in range(start_idx + 1, len(lines)):
                line = lines[i]
                if not line.strip():
                    result.append(line)
                    continue
                
                current_indent = len(line) - len(line.lstrip())
                if current_indent <= base_indent:
                    break
                result.append(line)
            
            return '\n'.join(result)
    
    return text

def evaluate_model(model, tokenizer, device, model_name: str = "模型") -> Dict:
    """
    在HumanEval数据集上评估模型
    返回评估结果字典
    """
    log(f"\n{'='*60}")
    log(f"开始评估{model_name}（HumanEval数据集）")
    log(f"{'='*60}")
    
    if not os.path.exists(HUMANEVAL_DATASET_PATH):
        log(f"错误：HumanEval数据集文件不存在: {HUMANEVAL_DATASET_PATH}")
        return None
    
    try:
        # 确保模型在eval模式
        model.eval()
        
        # 清理CUDA状态
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.synchronize()
        
        # 读取数据集
        tasks = []
        with open(HUMANEVAL_DATASET_PATH, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    tasks.append(json.loads(line))
        
        if MAX_TASKS:
            tasks = tasks[:MAX_TASKS]
            log(f"限制评估任务数: {MAX_TASKS}")
        
        total_tasks = len(tasks)
        passed_tasks = 0
        failed_tasks = []
        results = []
        error_count = 0
        
        log(f"共 {total_tasks} 个任务")
        log(f"评估参数: max_tokens={EVAL_MAX_TOKENS}, temperature={EVAL_TEMPERATURE}, top_p={EVAL_TOP_P}")
        log("\n开始评估...\n")
        
        system_prompt = "你是一个专业的编程助手，擅长编写和解释代码。请根据给定的函数签名和文档字符串，实现该函数。"
        
        start_time = time.time()
        
        for idx, task in enumerate(tasks, 1):
            task_id = task['task_id']
            prompt = task['prompt']
            entry_point = task['entry_point']
            test_code = task['test']
            
            if idx % 10 == 0:
                elapsed = time.time() - start_time
                rate = (passed_tasks / idx * 100) if idx > 0 else 0
                log(f"进度: {idx}/{total_tasks} ({idx/total_tasks*100:.1f}%) | 通过: {passed_tasks} | 通过率: {rate:.2f}% | 用时: {elapsed:.1f}秒")
            
            try:
                # 生成代码
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ]
                
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                
                # 编码到CPU，再移到GPU
                model_inputs = tokenizer(
                    [text],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=2048
                )
                model_inputs = {k: v.to(device) for k, v in model_inputs.items()}
                
                with torch.no_grad():
                    generated_ids = model.generate(
                        **model_inputs,
                        max_new_tokens=EVAL_MAX_TOKENS,
                        temperature=EVAL_TEMPERATURE,
                        top_p=EVAL_TOP_P,
                        do_sample=True,
                        pad_token_id=tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                        num_beams=1
                    )
                
                # 提取生成的代码（只取新生成的部分）
                input_ids = model_inputs['input_ids']
                input_length = input_ids.shape[1]
                # generated_ids 包含输入+生成的部分，我们只需要生成的部分
                generated_tokens = generated_ids[0][input_length:]
                
                generated_code = tokenizer.decode(generated_tokens, skip_special_tokens=True)
                
                # 清理
                del model_inputs, generated_ids, generated_tokens
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                # 提取函数代码
                function_code = extract_function_code(generated_code, entry_point)
                
                # 构建完整代码用于测试
                full_code = prompt + function_code + "\n" + test_code
                
                # 执行测试
                try:
                    namespace = {}
                    exec(full_code, namespace)
                    
                    check_func = namespace.get('check')
                    candidate_func = namespace.get(entry_point)
                    
                    if check_func and candidate_func:
                        check_func(candidate_func)
                        passed_tasks += 1
                        results.append({"task_id": task_id, "status": "通过", "error": None})
                    else:
                        failed_tasks.append(task_id)
                        results.append({"task_id": task_id, "status": "函数未找到", "error": None})
                        
                except AssertionError:
                    failed_tasks.append(task_id)
                    results.append({"task_id": task_id, "status": "测试失败", "error": "AssertionError"})
                except SyntaxError as e:
                    failed_tasks.append(task_id)
                    error_msg = str(e)[:100]
                    results.append({"task_id": task_id, "status": "语法错误", "error": error_msg})
                except NameError as e:
                    failed_tasks.append(task_id)
                    error_msg = str(e)[:100]
                    results.append({"task_id": task_id, "status": "名称错误", "error": error_msg})
                except Exception as e:
                    failed_tasks.append(task_id)
                    error_type = type(e).__name__
                    error_msg = str(e)[:100]
                    results.append({"task_id": task_id, "status": error_type, "error": error_msg})
                    
            except RuntimeError as e:
                error_count += 1
                failed_tasks.append(task_id)
                error_msg = str(e)
                if "device-side assert" in error_msg or "CUDA error" in error_msg:
                    results.append({"task_id": task_id, "status": "CUDA错误", "error": "跳过"})
                    # 清理CUDA状态
                    if torch.cuda.is_available():
                        try:
                            torch.cuda.empty_cache()
                            torch.cuda.synchronize()
                        except:
                            pass
                else:
                    error_msg_short = error_msg[:100]
                    results.append({"task_id": task_id, "status": "运行时错误", "error": error_msg_short})
            
            # 定期清理
            if idx % 10 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # 计算最终结果
        elapsed_time = time.time() - start_time
        pass_rate = (passed_tasks / total_tasks * 100) if total_tasks > 0 else 0
        
        log("\n" + "=" * 60)
        log(f"{model_name}评估完成")
        log("=" * 60)
        log(f"总任务数: {total_tasks}")
        log(f"通过任务数: {passed_tasks}")
        log(f"失败任务数: {len(failed_tasks)}")
        log(f"错误数: {error_count}")
        log(f"通过率: {pass_rate:.2f}%")
        log(f"总用时: {elapsed_time:.1f}秒")
        log(f"平均每个任务: {elapsed_time/total_tasks:.2f}秒")
        
        return {
            "model_name": model_name,
            "total_tasks": total_tasks,
            "passed_tasks": passed_tasks,
            "failed_tasks_count": len(failed_tasks),
            "error_count": error_count,
            "pass_rate": pass_rate,
            "elapsed_time": elapsed_time,
            "avg_time_per_task": elapsed_time / total_tasks if total_tasks > 0 else 0,
            "failed_task_ids": failed_tasks[:50],  # 只保存前50个
            "detailed_results": results[:100]  # 只保存前100个详细结果
        }
        
    except Exception as e:
        log(f"评估过程中出错：{str(e)}")
        import traceback
        log(traceback.format_exc())
        return None

# ====== 对比结果 ======
def compare_results(original_result: Dict, finetuned_result: Dict):
    """对比两个模型的评估结果"""
    log("\n" + "=" * 60)
    log("模型对比结果")
    log("=" * 60)
    
    if original_result is None or finetuned_result is None:
        log("错误：无法对比，某个模型的评估结果缺失")
        return
    
    log(f"\n{'指标':<25} {'原始模型':<20} {'微调后模型':<20} {'提升':<15}")
    log("-" * 80)
    
    # 通过率对比
    orig_rate = original_result["pass_rate"]
    fine_rate = finetuned_result["pass_rate"]
    improvement = fine_rate - orig_rate
    log(f"{'通过率 (%)':<25} {orig_rate:<20.2f} {fine_rate:<20.2f} {improvement:+.2f}%")
    
    # 通过任务数对比
    orig_passed = original_result["passed_tasks"]
    fine_passed = finetuned_result["passed_tasks"]
    improvement_count = fine_passed - orig_passed
    log(f"{'通过任务数':<25} {orig_passed:<20} {fine_passed:<20} {improvement_count:+d}")
    
    # 总任务数
    log(f"{'总任务数':<25} {original_result['total_tasks']:<20} {finetuned_result['total_tasks']:<20} {'-':<15}")
    
    # 错误数对比
    orig_errors = original_result["error_count"]
    fine_errors = finetuned_result["error_count"]
    error_change = fine_errors - orig_errors
    log(f"{'错误数':<25} {orig_errors:<20} {fine_errors:<20} {error_change:+d}")
    
    # 平均时间对比
    orig_time = original_result["avg_time_per_task"]
    fine_time = finetuned_result["avg_time_per_task"]
    time_change = fine_time - orig_time
    log(f"{'平均时间/任务 (秒)':<25} {orig_time:<20.2f} {fine_time:<20.2f} {time_change:+.2f}秒")
    
    # 总用时对比
    orig_total = original_result["elapsed_time"]
    fine_total = finetuned_result["elapsed_time"]
    log(f"{'总用时 (秒)':<25} {orig_total:<20.1f} {fine_total:<20.1f} {'-':<15}")
    
    # 计算提升百分比
    if orig_rate > 0:
        improvement_percent = (improvement / orig_rate) * 100
        log(f"\n通过率相对提升: {improvement_percent:+.2f}%")
    
    # 分析失败任务
    orig_failed = set(original_result["failed_task_ids"])
    fine_failed = set(finetuned_result["failed_task_ids"])
    
    newly_passed = orig_failed - fine_failed  # 原来失败，现在通过的
    newly_failed = fine_failed - orig_failed  # 原来通过，现在失败的
    
    log(f"\n新通过的任务数: {len(newly_passed)}")
    if len(newly_passed) > 0:
        log(f"新通过的任务ID（前10个）: {list(newly_passed)[:10]}")
    
    log(f"\n新失败的任务数: {len(newly_failed)}")
    if len(newly_failed) > 0:
        log(f"新失败的任务ID（前10个）: {list(newly_failed)[:10]}")
    
    return {
        "original": original_result,
        "finetuned": finetuned_result,
        "improvement": {
            "pass_rate_improvement": improvement,
            "pass_rate_improvement_percent": (improvement / orig_rate * 100) if orig_rate > 0 else 0,
            "passed_tasks_improvement": improvement_count,
            "newly_passed_tasks": list(newly_passed),
            "newly_failed_tasks": list(newly_failed)
        }
    }

# ====== 主函数 ======
def main():
    """主函数"""
    log("=" * 60)
    log("模型对比评估")
    log("=" * 60)
    log(f"日志文件: {LOG_FILE}")
    log(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    all_results = {}
    
    # 步骤1: 评估原始模型
    log("\n" + "=" * 60)
    log("步骤1: 评估原始模型")
    log("=" * 60)
    
    original_model, original_tokenizer, original_device = load_model(
        ORIGINAL_MODEL_PATH, 
        "原始模型"
    )
    
    if original_model is None:
        log("错误：无法加载原始模型，退出")
        return
    
    original_result = evaluate_model(
        original_model, 
        original_tokenizer, 
        original_device,
        "原始模型"
    )
    
    if original_result:
        all_results["original"] = original_result
    
    # 清理原始模型
    del original_model, original_tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    
    # 步骤2: 评估微调后的模型
    log("\n" + "=" * 60)
    log("步骤2: 评估微调后的模型")
    log("=" * 60)
    
    finetuned_model, finetuned_tokenizer, finetuned_device = load_model(
        FINE_TUNED_MODEL_PATH,
        "微调后的模型",
        base_model_path=ORIGINAL_MODEL_PATH  # LoRA需要基础模型
    )
    
    if finetuned_model is None:
        log("错误：无法加载微调后的模型，退出")
        return
    
    finetuned_result = evaluate_model(
        finetuned_model,
        finetuned_tokenizer,
        finetuned_device,
        "微调后的模型"
    )
    
    if finetuned_result:
        all_results["finetuned"] = finetuned_result
    
    # 清理微调后的模型
    del finetuned_model, finetuned_tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    
    # 步骤3: 对比结果
    if original_result and finetuned_result:
        comparison = compare_results(original_result, finetuned_result)
        if comparison:
            all_results["comparison"] = comparison["improvement"]
    
    # 保存结果
    log(f"\n保存评估结果到: {RESULTS_FILE}")
    with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    
    log("\n" + "=" * 60)
    log("所有任务完成")
    log("=" * 60)
    log(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"日志已保存到: {LOG_FILE}")
    log(f"结果已保存到: {RESULTS_FILE}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("\n用户中断")
    except Exception as e:
        log(f"\n发生未处理的错误: {str(e)}")
        import traceback
        log(traceback.format_exc())
    finally:
        # 恢复标准输出
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_file.close()
        log(f"\n日志文件已关闭: {LOG_FILE}")

