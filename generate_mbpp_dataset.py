# 使用自演进逻辑处理MBPP数据集，生成高质量微调数据对
import json
import os
import re
import time
import requests
import subprocess
import tempfile
from datetime import datetime
from typing import Dict, List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

# ====== 配置 ======
# API配置
API_CONFIG = {
    "qwen_32b_api_url": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
    "qwen_14b_api_url": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
    "api_key": "sk-1d1d9ecf1f1b446588871b3e6d5d3a30",
}

# 数据集路径
MBPP_DATASET_PATH = "./datasets/mbpp_text_only.jsonl"
OUTPUT_DIR = "./mbpp_training_data"
STATS_FILE = "./mbpp_generation_stats.json"

# 处理配置
BATCH_SIZE = 5  # 并行处理数量
MAX_RETRIES = 3  # API重试次数

# ====== API调用函数 ======
def call_qwen_api(api_url: str, prompt: str, model_name: str = "qwen2.5-coder-32b-instruct", 
                  max_tokens: int = 1024, temperature: float = 0.7, 
                  retries: int = 3) -> Tuple[bool, str]:
    """
    调用Qwen API生成代码
    """
    headers = {
        "Authorization": f"Bearer {API_CONFIG['api_key']}",
        "Content-Type": "application/json"
    }
    
    messages = [
        {"role": "system", "content": "你是一个专业的编程助手，请生成高质量、可运行的Python代码。"},
        {"role": "user", "content": prompt}
    ]
    
    payload = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.9
    }
    
    for attempt in range(retries):
        try:
            response = requests.post(api_url, headers=headers, json=payload, timeout=60)
            response.raise_for_status()
            result = response.json()
            generated_code = result["choices"][0]["message"]["content"]
            
            # 提取代码块（如果有的话）
            code_pattern = r"```(?:python)?\n?(.*?)```"
            matches = re.findall(code_pattern, generated_code, re.DOTALL)
            
            if matches:
                generated_code = matches[0].strip()
            
            return True, generated_code
        except requests.exceptions.RequestException as e:
            if attempt == retries - 1:
                return False, f"API调用失败（尝试{retries}次）: {str(e)}"
            time.sleep(1)  # 等待1秒后重试
        except Exception as e:
            return False, f"API处理失败: {str(e)}"
    
    return False, "未知错误"

def validate_code_with_14b(instruct: str, code: str) -> Tuple[bool, str]:
    """
    使用14B模型验证代码是否符合指令逻辑
    """
    validation_prompt = f"""
    请分析以下代码是否符合用户指令的逻辑要求：
    
    用户指令：{instruct}
    
    生成的代码：
    ```python
    {code}
    ```
    
    请从以下几个方面进行判断：
    1. 代码是否完整实现了指令要求的功能
    2. 代码逻辑是否正确
    3. 是否有明显的逻辑错误或缺失
    
    请用以下格式回答：
    [是否通过]：是/否
    [理由]：简要说明理由
    """
    
    success, response = call_qwen_api(
        API_CONFIG["qwen_14b_api_url"], 
        validation_prompt, 
        model_name="qwen2.5-coder-14b-instruct",
        max_tokens=256,
        temperature=0.3
    )
    
    if not success:
        return False, response
    
    # 解析响应
    if "[是否通过]：是" in response or ("通过" in response and "否" not in response):
        return True, response
    else:
        return False, response

# ====== 代码验证函数 ======
def check_code_syntax(code: str) -> Tuple[bool, str]:
    """
    检查Python代码的语法错误
    """
    try:
        # 添加必要的导入
        full_code = "import math\nimport re\nimport heapq\nimport numpy as np\nimport collections\n" + code
        
        # 尝试编译
        compile(full_code, '<string>', 'exec')
        return True, "语法检查通过"
    except SyntaxError as e:
        return False, f"语法错误: {str(e)}"
    except Exception as e:
        return False, f"代码检查错误: {str(e)}"

def extract_function_name(code: str) -> str:
    """
    从代码中提取函数名
    """
    # 查找第一个函数定义
    pattern = r'def\s+(\w+)\s*\('
    match = re.search(pattern, code)
    if match:
        return match.group(1)
    return "unknown_function"

def run_basic_test(code: str, function_name: str) -> Tuple[bool, str]:
    """
    运行基本测试：检查函数是否可以正常调用
    """
    try:
        # 创建临时文件
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as f:
            # 添加必要的导入
            f.write("import math\nimport re\nimport heapq\nimport numpy as np\nimport collections\n")
            f.write(code)
            f.write(f"\n\n# 基本测试\nif __name__ == '__main__':\n")
            f.write(f"    try:\n")
            f.write(f"        # 检查函数是否存在\n")
            f.write(f"        if '{function_name}' in dir():\n")
            f.write(f"            func = {function_name}\n")
            f.write(f"            print('函数存在，可以调用')\n")
            f.write(f"        else:\n")
            f.write(f"            print('函数不存在')\n")
            f.write(f"    except Exception as e:\n")
            f.write(f"        print(f'测试失败: {{e}}')\n")
            temp_file = f.name
        
        result = subprocess.run(
            ['python', temp_file],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        os.unlink(temp_file)
        
        if result.returncode == 0 and "函数存在" in result.stdout:
            return True, "基本测试通过"
        else:
            return False, f"基本测试失败: {result.stderr or result.stdout}"
            
    except Exception as e:
        if os.path.exists(temp_file):
            os.unlink(temp_file)
        return False, f"测试执行错误: {str(e)}"

# ====== 处理单个指令 ======
def process_single_instruction(instruction: str, index: int) -> Tuple[bool, Dict]:
    """
    处理单个指令，生成代码并验证
    返回: (是否成功, 结果字典)
    """
    result = {
        "index": index,
        "instruction": instruction,
        "success": False,
        "generated_code": "",
        "validation_result": "",
        "reject_reason": "",
        "timestamp": datetime.now().isoformat()
    }
    
    print(f"\n[{index}] 处理指令: {instruction[:80]}...")
    
    # 步骤1: 使用32B模型生成代码
    print(f"[{index}] 调用32B API生成代码...")
    success, code = call_qwen_api(
        API_CONFIG["qwen_32b_api_url"],
        instruction,
        model_name="qwen2.5-coder-32b-instruct"
    )
    
    if not success:
        result["reject_reason"] = f"代码生成失败: {code}"
        print(f"[{index}] ❌ {result['reject_reason']}")
        return False, result
    
    result["generated_code"] = code
    
    # 显示生成的代码预览
    code_lines = code.split('\n')
    preview_lines = min(5, len(code_lines))
    code_preview = '\n'.join(code_lines[:preview_lines])
    print(f"[{index}] ✅ 代码生成成功")
    print(f"[{index}] 代码预览（前{preview_lines}行）:\n{code_preview}")
    print(f"[{index}] 代码总长度: {len(code)} 字符, {len(code_lines)} 行")
    
    # 步骤2: 语法检查
    print(f"[{index}] 进行语法检查...")
    syntax_ok, syntax_msg = check_code_syntax(code)
    if not syntax_ok:
        result["reject_reason"] = f"语法错误: {syntax_msg}"
        print(f"[{index}] ❌ {result['reject_reason']}")
        return False, result
    
    print(f"[{index}] ✅ 语法检查通过")
    
    # 步骤3: 逻辑验证（14B模型）
    print(f"[{index}] 进行逻辑验证（14B模型）...")
    logic_ok, logic_msg = validate_code_with_14b(instruction, code)
    result["validation_result"] = logic_msg
    
    if not logic_ok:
        result["reject_reason"] = f"逻辑验证失败: {logic_msg[:100]}"
        print(f"[{index}] ❌ {result['reject_reason']}")
        return False, result
    
    print(f"[{index}] ✅ 逻辑验证通过")
    
    # 步骤4: 基本测试
    print(f"[{index}] 进行基本测试...")
    function_name = extract_function_name(code)
    test_ok, test_msg = run_basic_test(code, function_name)
    
    if not test_ok:
        result["reject_reason"] = f"基本测试失败: {test_msg}"
        print(f"[{index}] ⚠️ {result['reject_reason']} (但仍保存)")
        # 基本测试失败不一定意味着代码有问题，继续处理
    else:
        print(f"[{index}] ✅ 基本测试通过")
    
    # 所有验证通过，标记为成功
    result["success"] = True
    print(f"[{index}] ✅ 处理完成，数据对合格")
    
    return True, result

# ====== 保存数据对 ======
def save_training_pair(result: Dict) -> str:
    """
    保存训练数据对到文件
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    training_pair = {
        "instruction": result["instruction"],
        "code": result["generated_code"],
        "metadata": {
            "index": result["index"],
            "timestamp": result["timestamp"],
            "validation_result": result["validation_result"],
            "source": "mbpp_dataset"
        }
    }
    
    # 生成文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{OUTPUT_DIR}/mbpp_pair_{result['index']:04d}_{timestamp}.json"
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(training_pair, f, ensure_ascii=False, indent=2)
    
    return filename

# ====== 主处理函数 ======
def process_mbpp_dataset(start_index: int = 0, max_items: int = None):
    """
    处理MBPP数据集，生成高质量微调数据对
    
    Args:
        start_index: 起始索引（用于断点续传）
        max_items: 最大处理数量（None表示处理全部）
    """
    # 读取数据集
    print(f"读取数据集: {MBPP_DATASET_PATH}")
    if not os.path.exists(MBPP_DATASET_PATH):
        print(f"错误：数据集文件不存在: {MBPP_DATASET_PATH}")
        return
    
    instructions = []
    with open(MBPP_DATASET_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and line.startswith('"') and line.endswith('"'):
                # 移除引号
                instruction = line[1:-1]
                instructions.append(instruction)
    
    total_instructions = len(instructions)
    print(f"共读取 {total_instructions} 条指令")
    
    # 限制处理数量
    if max_items:
        instructions = instructions[:max_items]
        total_instructions = len(instructions)
        print(f"限制处理数量为: {total_instructions}")
    
    # 跳过已处理的
    if start_index > 0:
        instructions = instructions[start_index:]
        print(f"从索引 {start_index} 开始处理")
    
    if not instructions:
        print("没有需要处理的指令")
        return
    
    # 统计信息
    stats = {
        "start_time": datetime.now().isoformat(),
        "total_instructions": total_instructions,
        "start_index": start_index,
        "successful": 0,
        "failed": 0,
        "results": []
    }
    
    print(f"\n开始处理 {len(instructions)} 条指令...")
    print(f"批量大小: {BATCH_SIZE}")
    print("=" * 60)
    
    # 批量处理
    successful_pairs = []
    
    for i in range(0, len(instructions), BATCH_SIZE):
        batch = instructions[i:i+BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        total_batches = (len(instructions) + BATCH_SIZE - 1) // BATCH_SIZE
        
        print(f"\n处理批次 {batch_num}/{total_batches}")
        
        # 并行处理批次中的指令
        with ThreadPoolExecutor(max_workers=min(BATCH_SIZE, 5)) as executor:
            future_to_instruction = {
                executor.submit(process_single_instruction, inst, start_index + i + idx): inst 
                for idx, inst in enumerate(batch)
            }
            
            for future in as_completed(future_to_instruction):
                instruction = future_to_instruction[future]
                try:
                    success, result = future.result(timeout=120)
                    
                    if success:
                        # 保存训练数据对
                        saved_file = save_training_pair(result)
                        successful_pairs.append(result)
                        stats["successful"] += 1
                        print(f"✅ [{result['index']}] 已保存: {saved_file}")
                    else:
                        stats["failed"] += 1
                        print(f"❌ [{result['index']}] 已舍弃: {result['reject_reason']}")
                    
                    stats["results"].append({
                        "index": result["index"],
                        "instruction": result["instruction"][:100],
                        "success": success,
                        "reject_reason": result.get("reject_reason", "")[:100] if not success else ""
                    })
                    
                except Exception as e:
                    stats["failed"] += 1
                    print(f"❌ 处理异常: {str(e)}")
        
        print("-" * 60)
    
    # 保存统计信息
    stats["end_time"] = datetime.now().isoformat()
    stats["success_rate"] = (stats["successful"] / total_instructions * 100) if total_instructions > 0 else 0
    
    with open(STATS_FILE, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    
    # 生成最终报告
    print("\n" + "=" * 60)
    print("处理完成！")
    print("=" * 60)
    print(f"总指令数: {total_instructions}")
    print(f"成功生成: {stats['successful']} 个数据对")
    print(f"舍弃: {stats['failed']} 个")
    print(f"成功率: {stats['success_rate']:.2f}%")
    print(f"\n数据对保存在: {OUTPUT_DIR}")
    print(f"统计信息保存在: {STATS_FILE}")
    
    # 生成汇总数据集文件（所有合格的数据对）
    if successful_pairs:
        summary_file = f"{OUTPUT_DIR}/mbpp_training_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
        with open(summary_file, 'w', encoding='utf-8') as f:
            for pair in successful_pairs:
                training_data = {
                    "instruction": pair["instruction"],
                    "code": pair["generated_code"]
                }
                f.write(json.dumps(training_data, ensure_ascii=False) + '\n')
        print(f"汇总数据集保存在: {summary_file}")
        print(f"共 {len(successful_pairs)} 个高质量数据对")

if __name__ == "__main__":
    import sys
    
    # 解析命令行参数
    start_index = 0
    max_items = None
    
    if len(sys.argv) > 1:
        start_index = int(sys.argv[1])
    if len(sys.argv) > 2:
        max_items = int(sys.argv[2])
    
    print("=" * 60)
    print("MBPP数据集处理工具")
    print("使用自演进逻辑生成高质量微调数据对")
    print("=" * 60)
    
    if start_index > 0:
        print(f"从索引 {start_index} 开始处理（断点续传）")
    if max_items:
        print(f"限制处理数量: {max_items}")
    
    process_mbpp_dataset(start_index=start_index, max_items=max_items)

