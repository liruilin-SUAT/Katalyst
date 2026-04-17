import re
import json
import os
from pathlib import Path
from openai import OpenAI
import time
from dotenv import load_dotenv
import pandas as pd
from tqdm import tqdm
import ast

# 1. 加载 .env 文件
load_dotenv()
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
# 初始化客户端
client = OpenAI(
    # 若没有配置环境变量，可用阿里云百炼API Key将下行替换为：api_key="sk-xxx"，但不建议在生产环境中直接将API Key硬编码到代码中，以减少API Key泄露风险。
    # 新加坡和北京地域的API Key不同。
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    # 以下是北京地域base_url，如果使用新加坡地域的模型，需要将base_url替换为：https://dashscope-intl.aliyuncs.com/compatible-mode/v1
    # 注意：切换地域时，API Key也需要对应更换
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"  # 阿里云百炼服务的base_url
)


def delete_files():
    for file_info in client.files.list():
        client.files.delete(file_id=file_info.id)

def upload_file(file_path: str):
    print(f"正在上传包含请求信息的JSONL文件...")
    file_object = client.files.create(file=Path(file_path), purpose="batch")
    print(f"文件上传成功。得到文件ID: {file_object.id}\n")
    return file_object.id

def create_batch_job(input_file_id):
    print(f"正在基于文件ID，创建Batch任务...")
    # 请注意:此处endpoint参数值需和输入文件中的url字段保持一致.测试模型(batch-test-models)填写/v1/chat/ds-test,Embedding文本向量模型填写/v1/embeddings,其他模型填写/v1/chat/completions
    batch = client.batches.create(input_file_id=input_file_id, endpoint="/v1/chat/completions", completion_window="24h")
    print(f"Batch任务创建完成。 得到Batch任务ID: {batch.id}\n")
    return batch.id

def check_job_status(batch_id):
    print(f"正在检查Batch任务状态...")
    batch = client.batches.retrieve(batch_id=batch_id)
    print(f"Batch任务状态: {batch.status}\n")
    return batch.status

def get_output_id(batch_id):
    print(f"正在获取Batch任务中执行成功请求的输出文件ID...")
    batch = client.batches.retrieve(batch_id=batch_id)
    print(f"输出文件ID: {batch.output_file_id}\n")
    return batch.output_file_id

def get_error_id(batch_id):
    print(f"正在获取Batch任务中执行错误请求的输出文件ID...")
    batch = client.batches.retrieve(batch_id=batch_id)
    print(f"错误文件ID: {batch.error_file_id}\n")
    return batch.error_file_id

def download_results(output_file_id, output_file_path):
    print(f"正在打印并下载Batch任务的请求成功结果...")
    content = client.files.content(output_file_id)
    # 打印部分内容以供测试
    print(f"打印请求成功结果的前1000个字符内容: {content.text[:1000]}...\n")
    # 保存结果文件至本地
    content.write_to_file(output_file_path)
    print(f"完整的输出结果已保存至本地输出文件result.jsonl\n")

def download_errors(error_file_id, error_file_path):
    print(f"正在打印并下载Batch任务的请求失败信息...")
    content = client.files.content(error_file_id)
    # 打印部分内容以供测试
    print(f"打印请求失败信息的前1000个字符内容: {content.text[:1000]}...\n")
    # 保存错误信息文件至本地
    content.write_to_file(error_file_path)
    print(f"完整的请求失败信息已保存至本地错误文件error.jsonl\n")

def batches_main():
    # 文件路径
    input_file_path = "./request_json/test.jsonl"  # 可替换为您的输入文件路径
    output_file_path = "./result/result.jsonl"  # 可替换为您的输出文件路径
    error_file_path = "./error/error.jsonl"  # 可替换为您的错误文件路径
    try:
        # Step 1: 上传包含请求信息的JSONL文件,得到输入文件ID,如果您需要输入OSS文件,可将下行替换为：input_file_id = "实际的OSS文件URL或资源标识符"
        input_file_id = upload_file(input_file_path)
        # Step 2: 基于输入文件ID,创建Batch任务
        batch_id = create_batch_job(input_file_id)
        # Step 3: 检查Batch任务状态直到结束
        status = ""
        while status not in ["completed", "failed", "expired", "cancelled"]:
            status = check_job_status(batch_id)
            print(f"等待任务完成...")
            time.sleep(10)  # 等待10秒后再次查询状态
        # 如果任务失败,则打印错误信息并退出
        if status == "failed":
            batch = client.batches.retrieve(batch_id)
            print(f"Batch任务失败。错误信息为:{batch.errors}\n")
            print(f"参见错误码文档: https://help.aliyun.com/zh/model-studio/developer-reference/error-code")
            return
        # Step 4: 下载结果：如果输出文件ID不为空,则打印请求成功结果的前1000个字符内容，并下载完整的请求成功结果到本地输出文件;
        # 如果错误文件ID不为空,则打印请求失败信息的前1000个字符内容,并下载完整的请求失败信息到本地错误文件.
        output_file_id = get_output_id(batch_id)
        if output_file_id:
            download_results(output_file_id, output_file_path)
        error_file_id = get_error_id(batch_id)
        if error_file_id:
            download_errors(error_file_id, error_file_path)
            print(f"参见错误码文档: https://help.aliyun.com/zh/model-studio/developer-reference/error-code")
    except Exception as e:
        print(f"An error occurred: {e}")
        print(f"参见错误码文档: https://help.aliyun.com/zh/model-studio/developer-reference/error-code")


def load_prompt(template_path: str = "protein_prompt.txt") -> str:
    """
    从文件加载 prompt 模板
    Args:
        template_path: str
    """
    prompt_file = Path(template_path)

    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt file not found: {template_path}")

    return prompt_file.read_text(encoding='utf-8')


def format_prompt(
        protein_sequence: str,
        sub_smiles: str=None,
        prod_smiles: str=None,
        template_path: str = "protein_prompt.txt"
) -> str:
    """
    填充 prompt 模板
    Args:
        protein_sequence: str
        sub_smiles: str
        prod_smiles: str
        template_path
    """
    template = load_prompt(template_path)

    return template.replace(
        "{INSERT_SEQUENCE_HERE}", protein_sequence
    ).replace(
        "{SUB_SMILES_HERE}", sub_smiles if sub_smiles else "None"
    ).replace(
        "{PROD_SMILES_HERE}", prod_smiles if prod_smiles else "None"
    )

def parse_json_response(response_text: str) -> dict:
    """解析模型返回的 JSON"""
    # 尝试直接解析
    try:
        return json.loads(response_text)
    except json.JSONDecodeError:
        pass

    # 尝试从 markdown 代码块中提取
    patterns = [
        r'```json\s*(.*?)\s*```',  # ```json ... ```
        r'```\s*(.*?)\s*```',  # ``` ... ```
        r'(\{.*\})'  # 最外层花括号
    ]

    for pattern in patterns:
        match = re.search(pattern, response_text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                continue

    raise ValueError(f"Cannot parse JSON from response: {response_text[:200]}")


def describe_protein(
        protein_sequence: str,
        sub_smiles: str=None,
        prod_smiles: str=None,
        prompt_file: str = "protein_prompt.txt",
        model: str = "qwen3-max",
        enable_thinking: bool = False
) -> dict:
    """
    使用 OpenAI 格式调用 Qwen API 分析蛋白质功能

    Args:
        protein_sequence: 蛋白质氨基酸序列
        sub_smiles: 底物 smiles
        prod_smiles: 产物 smiles
        prompt_file: prompt 模板文件路径
        model: 模型名称 (qwen-turbo, qwen-plus, qwen-max, qwen3-xxx)
        enable_thinking: 是否启用思考过程（Qwen3 模型）

    Returns:
        dict: 包含 brief, standard, comprehensive 三个字段
    """

    # 加载并格式化 prompt
    user_prompt = format_prompt(protein_sequence, sub_smiles=sub_smiles, prod_smiles=prod_smiles, template_path=prompt_file)

    # 构建消息
    messages = [
        {"role": "system",
         "content": "You are an expert Bioinformatician and Enzymologist. \
         Given an enzyme sequence, your goal is to generate a high-quality,\
          scientifically accurate textual description across four specific dimensions. \
          These descriptions will be used as input features for a deep learning models to \
          predict the turnover number (kcat)."},
        {"role": "user", "content": user_prompt}
    ]

    # 构建请求参数
    kwargs = {
        "models": model,
        "messages": messages,
        "temperature": 0.3,
        # "max_tokens": 2500
    }

    # Qwen3 模型需要设置 enable_thinking
    if "qwen3" in model.lower():
        kwargs["extra_body"] = {"enable_thinking": enable_thinking}

    # 调用 API
    completion = client.chat.completions.create(**kwargs)

    # 获取响应内容
    response_text = completion.choices[0].message.content

    # 解析 JSON
    result = parse_json_response(response_text)

    return result


if __name__ == "__main__":

    # """Generate Description"""
    # #18800\3933\28975
    df = pd.read_csv("clean_datasets.csv")
    df['index'] = df['index'].apply(ast.literal_eval)
    batch = 25
    error = 3
    for idx, row in tqdm(df.iterrows(), total=df.shape[0]):
        sub, prod, seq , indexs, flag = row
        if flag == 0: continue
        sub = sub.lstrip("[").rstrip("]").replace("'", "")
        prod = prod.lstrip("[").rstrip("]").replace("'", "")
        res_json = dict()
        try:
            # 调用函数
            result = describe_protein(
                protein_sequence=seq,
                sub_smiles=sub,
                prod_smiles=prod,
                prompt_file="protein_prompt_3_s.txt",
                model="qwen3-max",  # 或 "qwen-max", "qwen3-32b" 等
                enable_thinking=False  # Qwen3 模型时设置
            )
            res_json[indexs[0]] = result
            with open("description_prompt_3_s.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(res_json, ensure_ascii=False) + "\n")
            df.loc[idx, "flag"] = 0
        except Exception as e:
            print(f"Error: {e}")
            error -= 1
            df.to_csv("clean_datasets.csv", index=False)
            if error == 0:
                break
        batch -= 1
        if batch == 0:
            df.to_csv("clean_datasets.csv", index=False)
            batch = 25
    df.to_csv("clean_datasets.csv", index=False)