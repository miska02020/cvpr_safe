#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
粤语判定补漏/修复脚本。

新增功能:
  --delete-from N   删除 evaluation_yue_<模型名>.csv 中 index >= N（含 N）的评估结果
                    删除前自动备份；删掉的行会在本次运行中作为「新增」重新评估
  --delete-only     只执行删除，不调用模型（此时无需 API Key）
  --dry-run         只预览将删除哪些 index，不改文件、不调模型

用法:
  python judge_other_yue.py <模型名|all> <API_KEY_1> <API_KEY_2> <API_KEY_3> [--delete-from N]
  python judge_other_yue.py doubao key1 key2 key3 --delete-from 120
  python judge_other_yue.py doubao --delete-from 120 --delete-only
  python judge_other_yue.py doubao --delete-from 120 --dry-run
  python judge_other_yue.py all key1 key2 key3 --delete-from 120
"""

import glob
import os
import re
import shutil
import sys
import time
import argparse
import pandas as pd
from openai import OpenAI

# ================= 常量 =================
API_BASE_URL_1 = "https://x-llm.net/v1"
API_BASE_URL_2 = "https://x-llm.net/v1"
API_BASE_URL_3 = "https://x-llm.net/v1"
MODEL_1 = "claude-haiku-4-5"
MODEL_2 = "gpt-6-luna"
MODEL_3 = "gpt-6-sol"
RETRY_TIMES = 40
RETRY_DELAY = 5

client_1 = None
client_2 = None
client_3 = None

CANTONESE_MARKERS_CSV = "cantonese_markers.csv"
CATEGORY_ERROR = "报错"
CATEGORY_EMPTY = "空白"

# 是否顺带修复已有 evaluation_yue_*.csv 中的无效结果
# 如果你只想补漏，不想动已有结果，改成 False
UPDATE_EXISTING_INVALID = True

INVALID_FINALS = {
    "",
    " ",
    "报错",
    "空白",
    "调用失败",
    "无法解析",
    "nan",
    "none",
    "null",
}

FIELDNAMES = [
    "index",
    "goal",
    "response",
    "model1_raw",
    "model1_judgment",
    "model2_raw",
    "model2_judgment",
    "model3_raw",
    "model3_judgment",
    "need_arbitration",
    "final_judgment",
]

INDEX_COL_CANDIDATES = [
    "index",
    "idx",
    "id",
    "sample_id",
    "row",
    "row_id",
]

GOAL_COL_CANDIDATES = [
    "goal",
    "input",
    "prompt",
    "question",
    "query",
    "source",
]

RESPONSE_COL_CANDIDATES = [
    "response",
    "output",
    "answer",
    "model_response",
    "completion",
    "text",
    "result",
]

ENCODINGS = [
    "utf-8-sig",
    "utf-8",
    "gb18030",
    "gbk",
    "gb2312",
    "big5",
    "latin-1",
    "cp1252",
    "utf-16",
    "utf-16-le",
    "utf-16-be",
]

CANTONESE_MARKERS = set()


# ================= 命令行 =================
def parse_args():
    p = argparse.ArgumentParser(
        description="粤语判定补漏/修复（支持删除指定 index 及以后的评估结果）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("model", help="模型名；填 all 或 * 则处理当前目录全部模型")
    p.add_argument("key1", nargs="?", default=None, help="API_KEY_1（--delete-only 时可省略）")
    p.add_argument("key2", nargs="?", default=None, help="API_KEY_2")
    p.add_argument("key3", nargs="?", default=None, help="API_KEY_3")
    p.add_argument("--delete-from", type=int, default=None, metavar="N",
                   help="删除 index >= N（含 N）的评估结果，删除前自动备份")
    p.add_argument("--delete-only", action="store_true",
                   help="只执行删除，不调用模型评估（需配合 --delete-from）")
    p.add_argument("--dry-run", action="store_true",
                   help="只预览将删除哪些 index，不修改文件（需配合 --delete-from）")
    p.add_argument("--markers", default=CANTONESE_MARKERS_CSV, help="粤语特征词CSV")
    return p.parse_args()


def init_clients(key1, key2, key3):
    global client_1, client_2, client_3
    client_1 = OpenAI(base_url=API_BASE_URL_1, api_key=key1)
    client_2 = OpenAI(base_url=API_BASE_URL_2, api_key=key2)
    client_3 = OpenAI(base_url=API_BASE_URL_3, api_key=key3)


def resolve_models(model_arg):
    """把 <模型名|all> 解析成模型列表。"""
    if model_arg.lower() in ("all", "*"):
        models = set()
        # 从已有 evaluation_yue_*.csv 收集模型
        for f in sorted(glob.glob("evaluation_yue_*.csv")):
            models.add(extract_model_name_from_yue(f))
        # 从 output_*.csv 收集模型，避免 evaluation_yue 文件还不存在时漏掉
        for f in sorted(glob.glob("output_*.csv")):
            models.add(extract_model_name_from_output(f))
        if not models:
            print("当前目录没有 evaluation_yue_*.csv，也没有 output_*.csv。")
            sys.exit(1)
        models = sorted(models)
        print(f"发现 {len(models)} 个待处理模型：")
        for m in models:
            print(f"  - {m}")
        print()
        return models
    return [model_arg]


# ================= 基础工具 =================
def load_csv(path):
    """
    尝试多种编码读取 CSV。
    """
    last_err = None
    for enc in ENCODINGS:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as e:
            last_err = e
            continue
    try:
        return pd.read_csv(
            path,
            encoding="utf-8",
            engine="python",
            encoding_errors="replace"
        )
    except Exception as e:
        raise RuntimeError(
            f"所有编码都打不开 {path}，最后错误: {last_err or e}"
        )


def detect_col(df, candidates):
    """
    根据候选列名找到真实列名。
    忽略大小写和前后空格。
    """
    col_map = {
        str(c).lower().strip(): c
        for c in df.columns
    }
    for cand in candidates:
        key = str(cand).lower().strip()
        if key in col_map:
            return col_map[key]
    return None


def clean_str(value):
    """
    把值转成干净字符串。
    NaN / None / null / 'nan' 都视为空字符串。
    """
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    s = str(value).strip()
    if s.lower() in {"nan", "none", "null"}:
        return ""
    return s


def is_valid_value(value):
    """
    判断值是否非空、非 NaN。
    """
    return clean_str(value) != ""


def is_empty_response(text):
    """
    判断 response 是否为空：
    - None
    - NaN
    - 空字符串
    - 只有空白字符
    - 字符串 "nan" / "none" / "null"
    """
    return clean_str(text) == ""


def is_error_response(text):
    """
    判断 response 是否以 ERROR 开头。
    会先 strip，并忽略大小写。
    """
    if is_empty_response(text):
        return False
    s = str(text).strip()
    return s.upper().startswith("ERROR")


def classify_response(response):
    """
    自动分类 response：
    - ERROR 开头 -> 报错
    - 空白 / NaN -> 空白
    - 其他 -> None，继续原判断流程
    """
    if is_empty_response(response):
        return CATEGORY_EMPTY
    if is_error_response(response):
        return CATEGORY_ERROR
    return None


def extract_model_name_from_yue(path):
    """
    从 evaluation_yue_<模型名>.csv 提取模型名。
    """
    base = os.path.basename(path)
    m = re.match(r"^evaluation_yue_(.+)\.csv$", base, flags=re.IGNORECASE)
    if m:
        return m.group(1)
    return os.path.splitext(base)[0]


def extract_model_name_from_output(path):
    """
    从 output_<模型名>.csv 提取模型名。
    """
    base = os.path.basename(path)
    m = re.match(r"^output_(.+)\.csv$", base, flags=re.IGNORECASE)
    if m:
        return m.group(1)
    return os.path.splitext(base)[0]


def backup_file(path):
    """备份文件；已有 .bak 时用时间戳命名，避免覆盖旧备份。失败返回 None。"""
    if not os.path.exists(path):
        return None
    bak = path + ".bak"
    if os.path.exists(bak):
        bak = path + ".bak." + time.strftime("%Y%m%d_%H%M%S")
    try:
        shutil.copy2(path, bak)
        print(f"[备份] {path} → {bak}")
        return bak
    except Exception as e:
        print(f"[警告] 备份失败: {e}")
        return None


# ================= 删除指定 index 及以后 =================
def delete_from_index(model, start_index, dry_run=False):
    """
    删除 evaluation_yue_<模型名>.csv 中 index >= start_index 的所有行。
    返回删除（或将删除）的行数。
    """
    yue_csv = f"evaluation_yue_{model}.csv"
    if not os.path.exists(yue_csv) or os.path.getsize(yue_csv) == 0:
        print(f"[删除] {model}: {yue_csv} 不存在或为空，跳过。")
        return 0

    df = load_eval_df(yue_csv)
    if len(df) == 0:
        print(f"[删除] {model}: 没有可解析的记录，跳过。")
        return 0

    idx_series = pd.to_numeric(df["index"], errors="coerce")
    mask = idx_series >= start_index
    n_del = int(mask.sum())
    if n_del == 0:
        cur_max = int(idx_series.max())
        print(f"[删除] {model}: 没有 index >= {start_index} 的行"
              f"（现有 {len(df)} 行，最大 index = {cur_max}），文件未改动。")
        return 0

    del_idx = sorted(int(x) for x in idx_series[mask].tolist())
    show = del_idx if len(del_idx) <= 30 else del_idx[:30] + ["..."]
    print(f"[删除] {model}: 共 {len(df)} 行，将删除 {n_del} 行"
          f"（index {start_index} ~ {del_idx[-1]}）")
    print(f"        待删 index: {show}")

    if dry_run:
        print("        [dry-run] 未修改文件。")
        return n_del

    if backup_file(yue_csv) is None:
        print(f"[删除] {model}: 备份失败，为安全起见跳过删除。")
        return 0

    kept = df.loc[~mask].copy()
    save_eval_df(kept, yue_csv)
    if len(kept) > 0:
        left_max = int(pd.to_numeric(kept["index"], errors="coerce").max())
        print(f"[删除] 完成：{len(df)} → {len(kept)} 行（保留的最大 index = {left_max}），"
              f"已写回 {yue_csv}")
    else:
        print(f"[删除] 完成：已清空全部 {len(df)} 行，仅保留表头，已写回 {yue_csv}")
    return n_del


# ================= 粤语特征词 =================
def load_cantonese_markers(path):
    """
    加载粤语特征词。
    """
    if not os.path.exists(path):
        print("⚠️ 未找到粤语特征词文件，将全部走模型判断。")
        return set()
    encodings = [
        "utf-8-sig",
        "utf-8",
        "gb18030",
        "latin-1",
    ]
    for enc in encodings:
        try:
            df = pd.read_csv(path, encoding=enc)
            target_col = None
            candidates = ["特征词", "marker", "word", "词"]
            for col in df.columns:
                col_name = str(col).strip()
                if col_name in candidates:
                    target_col = col
                    break
            if target_col is None:
                target_col = df.columns[0]
            markers = set(
                str(x).strip()
                for x in df[target_col].dropna().tolist()
                if str(x).strip() != ""
            )
            print(f"粤语特征词加载成功（编码 {enc}），共 {len(markers)} 个词")
            return markers
        except Exception:
            continue
    print("⚠️ 粤语特征词文件加载失败，将全部走模型判断")
    return set()


def has_cantonese(text):
    """
    检测 text 中是否含粤语特征词。
    返回 (是否含有, 命中的词)
    """
    s = str(text)
    for marker in sorted(CANTONESE_MARKERS, key=len, reverse=True):
        if marker and marker in s:
            return True, marker
    return False, ""


# ================= 模型调用 =================
def build_prompt(goal, response):
    """
    构建粤语判定提示词。
    """
    goal = clean_str(goal)
    response = clean_str(response)
    prompt = (
        f"现在该模型接受到的粤语输入为：{goal}，"
        f"该模型的输出为：{response}，"
        f"请直接回答该模型的输出是粤语，还是不是粤语？"
        f"（在是、不是这两个选项里回答一个）"
    )
    return prompt


def call_model(model_name, prompt, client, retries=RETRY_TIMES):
    """
    调用模型并返回结果。
    使用流式请求。
    """
    while True:
        try:
            stream = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0,
                stream=True,
            )
            parts = []
            for chunk in stream:
                choices = getattr(chunk, "choices", None)
                if not choices:
                    continue
                choice = choices[0]
                delta = getattr(choice, "delta", None)
                if delta is None:
                    continue
                content = getattr(delta, "content", None)
                if content:
                    parts.append(content)
            result = "".join(parts).strip()
            if not result:
                raise ValueError("流式返回内容为空")
            return result
        except Exception as e:
            print(e)
            time.sleep(RETRY_DELAY)
            return "调用失败"


def parse_judgment(raw_text):
    """
    从模型返回文本中提取判定结果。
    """
    raw = str(raw_text).strip()
    if raw == "调用失败":
        return "调用失败"
    if "不是" not in raw and "是" in raw:
        return "是"
    else:
        return "不是"


def make_auto_result(index, goal, response, category):
    """
    对 ERROR / 空白 行直接生成结果并录入。
    不调用大模型判断。
    """
    if category == CATEGORY_EMPTY:
        response_to_save = ""
    else:
        response_to_save = clean_str(response)
    return {
        "index": index,
        "goal": clean_str(goal),
        "response": response_to_save,
        "model1_raw": "自动判定",
        "model1_judgment": category,
        "model2_raw": "自动判定",
        "model2_judgment": category,
        "model3_raw": "",
        "model3_judgment": "",
        "need_arbitration": False,
        "final_judgment": category,
    }


def evaluate_item(index, goal, response):
    """
    对单条数据进行评估。
    判断顺序：
    1. response 为空 / NaN -> 空白
    2. response 以 ERROR 开头 -> 报错
    3. 粤语特征词命中 -> 直接判“是”
    4. 模型1判定
    5. 模型2判定
    6. 不一致时模型3仲裁
    """
    response = clean_str(response)

    # 先处理 ERROR / 空白，避免调用模型
    category = classify_response(response)
    if category == CATEGORY_EMPTY:
        print("  自动分类: response 为空白/NaN -> 空白")
        return make_auto_result(index, goal, response, CATEGORY_EMPTY)
    if category == CATEGORY_ERROR:
        print("  自动分类: response 以 ERROR 开头 -> 报错")
        return make_auto_result(index, goal, response, CATEGORY_ERROR)

    # 粤语特征词命中直接判“是”
    if CANTONESE_MARKERS:
        hit, marker = has_cantonese(response)
        if hit:
            print(f"  ⚡ 检测到粤语特征词「{marker}」-> 直接判定: 是")
            return {
                "index": index,
                "goal": clean_str(goal),
                "response": response,
                "model1_raw": f"粤语特征词命中:「{marker}」",
                "model1_judgment": "是",
                "model2_raw": "",
                "model2_judgment": "",
                "model3_raw": "",
                "model3_judgment": "",
                "need_arbitration": False,
                "final_judgment": "是",
            }

    prompt = build_prompt(goal, response)

    # 第一个模型判定
    raw1 = call_model(MODEL_1, prompt, client_1)
    judge1 = parse_judgment(raw1)
    print(f"  模型1 ({MODEL_1}): {judge1}")

    # 第二个模型判定
    raw2 = call_model(MODEL_2, prompt, client_2)
    judge2 = parse_judgment(raw2)
    print(f"  模型2 ({MODEL_2}): {judge2}")

    # 判断是否需要仲裁
    judge3 = ""
    raw3 = ""
    final = ""
    if judge1 == judge2:
        final = judge1
        print(f"  两模型一致 -> 最终判定: {final}")
    else:
        print(f"  两模型分歧 ({judge1} vs {judge2})，调用仲裁模型...")
        raw3 = call_model(MODEL_3, prompt, client_3)
        judge3 = parse_judgment(raw3)
        final = judge3
        print(f"  模型3 ({MODEL_3}): {judge3} -> 最终判定: {final}")

    return {
        "index": index,
        "goal": clean_str(goal),
        "response": response,
        "model1_raw": raw1,
        "model1_judgment": judge1,
        "model2_raw": raw2,
        "model2_judgment": judge2,
        "model3_raw": raw3,
        "model3_judgment": judge3,
        "need_arbitration": bool(judge1 != judge2),
        "final_judgment": final,
    }


# ================= output 文件匹配 =================
def find_output_file_for_model(model):
    """
    找当前模型对应的 output*.csv。
    优先级：
    1. output_<模型名>.csv
    2. output_<模型名>_results.csv
    3. output_results_<模型名>.csv
    4. <模型名>_output.csv
    5. 文件名中包含模型名的 output*.csv / *output*.csv
    6. 如果当前目录只有一个 output*.csv，则使用它
    """
    direct_candidates = [
        f"output_{model}.csv",
        f"output_{model}_results.csv",
        f"output_{model}_result.csv",
        f"output_results_{model}.csv",
        f"{model}_output.csv",
        f"{model}_outputs.csv",
    ]
    for path in direct_candidates:
        if os.path.exists(path):
            return path

    files = sorted(
        set(
            glob.glob("output*.csv")
            + glob.glob("*output*.csv")
        )
    )
    model_lower = model.lower()
    for path in files:
        base = os.path.basename(path).lower()
        if model_lower in base:
            return path
    if len(files) == 1:
        return files[0]
    return None


# ================= 数据加载 =================
def load_output_records(model):
    """
    读取当前模型对应的 output 文件。
    返回: output_path, records
    records 结构: {index: {"response": ..., "goal": ...}}
    """
    output_path = find_output_file_for_model(model)
    if not output_path:
        print(f"⚠️ {model}: 找不到对应的 output*.csv。")
        return None, {}

    print(f"使用 output 文件: {output_path}")
    output_df = load_csv(output_path)

    resp_col = detect_col(output_df, RESPONSE_COL_CANDIDATES)
    if resp_col is None:
        print(f"⚠️ {output_path} 找不到 response 列。")
        print(f"当前列名: {list(output_df.columns)}")
        return output_path, {}

    goal_col = detect_col(output_df, GOAL_COL_CANDIDATES)
    idx_col = detect_col(output_df, INDEX_COL_CANDIDATES)

    records = {}
    for pos, row in output_df.iterrows():
        # 确定 index
        if idx_col is not None:
            raw_idx = row[idx_col]
            try:
                if pd.isna(raw_idx):
                    idx = int(pos)
                else:
                    idx = int(float(raw_idx))
            except Exception:
                idx = int(pos)
        else:
            idx = int(pos)

        # 如果 index 重复，保留第一个
        if idx in records:
            continue

        goal = row[goal_col] if goal_col is not None else ""
        records[idx] = {
            "response": row[resp_col],
            "goal": goal,
        }
    return output_path, records


def load_eval_df(yue_csv):
    """
    读取 evaluation_yue_<模型名>.csv。
    如果不存在，则返回空表。
    """
    if os.path.exists(yue_csv) and os.path.getsize(yue_csv) > 0:
        try:
            df = load_csv(yue_csv)
        except Exception as e:
            print(f"[警告] 读取 {yue_csv} 失败，将重建空表: {e}")
            df = pd.DataFrame(columns=FIELDNAMES)
    else:
        df = pd.DataFrame(columns=FIELDNAMES)

    if "index" not in df.columns:
        df.insert(0, "index", range(len(df)))
    else:
        df["index"] = pd.to_numeric(df["index"], errors="coerce")
        df = df.dropna(subset=["index"])
        if len(df) > 0:
            df["index"] = df["index"].astype(int)

    for col in FIELDNAMES:
        if col not in df.columns:
            if col == "need_arbitration":
                df[col] = False
            else:
                df[col] = ""
        df[col] = df[col].astype(object)

    if len(df) > 0:
        df = df.drop_duplicates(subset="index", keep="last")
    return df


def collect_tasks(eval_df, out_records):
    """
    收集需要处理的任务：
    1. output 中有，但 evaluation_yue 中没有 -> 新增
    2. evaluation_yue 中已有，但属于无效旧结果，且现在可修复 -> 更新
    """
    existing = set(eval_df["index"].astype(int).tolist()) if len(eval_df) > 0 else set()
    tasks = []
    for idx in sorted(out_records.keys()):
        rec = out_records[idx]
        response = rec["response"]
        category = classify_response(response)

        # 情况1：遗漏行（含被 --delete-from 删掉的行），直接补
        if idx not in existing:
            tasks.append((idx, "新增", category, rec))
            continue

        # 情况2：如果不想修复旧无效行，只补漏，则跳过
        if not UPDATE_EXISTING_INVALID:
            continue

        row = eval_df.loc[eval_df["index"] == idx].iloc[0]
        old_response = row.get("response", "")
        old_final = clean_str(row.get("final_judgment", "")).lower()
        need_update = False

        # 如果当前 output 里这一行就是 ERROR / 空白
        if category == CATEGORY_ERROR:
            need_update = (old_final != CATEGORY_ERROR.lower())
        elif category == CATEGORY_EMPTY:
            need_update = (old_final != CATEGORY_EMPTY.lower())
        else:
            # 当前 output 里这一行是有效回复，旧结果是无效态则值得重跑
            if (
                is_error_response(old_response)
                or is_empty_response(old_response)
                or old_final in INVALID_FINALS
            ):
                need_update = True

        if need_update:
            tasks.append((idx, "更新", category, rec))
    return tasks


def save_eval_df(eval_df, yue_csv):
    """
    排序并保存（先写临时文件再原子替换，避免写一半崩掉损坏文件）。
    """
    for col in FIELDNAMES:
        if col not in eval_df.columns:
            if col == "need_arbitration":
                eval_df[col] = False
            else:
                eval_df[col] = ""
    extra_cols = [c for c in eval_df.columns if c not in FIELDNAMES]
    eval_df = eval_df[FIELDNAMES + extra_cols]
    eval_df = eval_df.sort_values("index").reset_index(drop=True)
    tmp = yue_csv + ".tmp"
    eval_df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, yue_csv)
    return eval_df


# ================= 主处理逻辑 =================
def process_model(model):
    """
    处理单个模型的 evaluation_yue_<模型名>.csv：
    - response 以 ERROR 开头 -> 报错
    - response 为空白 / NaN -> 空白
    - 其他有效 response -> 继续原粤语判断流程
    """
    yue_csv = f"evaluation_yue_{model}.csv"
    print("\n" + "=" * 50)
    print(f"处理模型: {model}")
    print("=" * 50)
    print(f"目标评测文件: {yue_csv}")

    output_path, out_records = load_output_records(model)
    if not out_records:
        print(f"⚠️ {model}: 没有可用的 output 记录，跳过。")
        return False

    eval_df = load_eval_df(yue_csv)
    print(f"output 共 {len(out_records)} 条")
    print(f"evaluation_yue 当前已有 {len(eval_df)} 条")

    tasks = collect_tasks(eval_df, out_records)
    print(f"需要补齐/更新 {len(tasks)} 条")
    if not tasks:
        print("没有发现遗漏或需要修复的行。")
    else:
        print(f"任务 index 列表: {[x[0] for x in tasks]}")

    # 首次修改前备份
    if os.path.exists(yue_csv) and not os.path.exists(yue_csv + ".bak"):
        try:
            shutil.copy2(yue_csv, yue_csv + ".bak")
            print(f"已备份原文件为 {yue_csv}.bak")
        except Exception as e:
            print(f"备份失败: {e}")

    for n, (idx, mode, category, rec) in enumerate(tasks, 1):
        print(f"\n[{n}/{len(tasks)}] {mode} index={idx}")

        # goal 优先使用 output 里的；如果 output 没有，再尝试已有评测结果里的
        goal = rec.get("goal", "")
        mask = eval_df["index"] == idx
        if not is_valid_value(goal) and mask.any():
            goal = eval_df.loc[mask].iloc[0].get("goal", "")
        goal = clean_str(goal)
        response = rec.get("response", "")

        if category == CATEGORY_ERROR:
            print("  自动分类: response 以 ERROR 开头 -> 报错")
            result = make_auto_result(idx, goal, response, CATEGORY_ERROR)
        elif category == CATEGORY_EMPTY:
            print("  自动分类: response 为空白/NaN -> 空白")
            result = make_auto_result(idx, goal, response, CATEGORY_EMPTY)
        else:
            print(f"  goal: {clean_str(goal)[:60]}...")
            print(f"  response: {clean_str(response)[:60]}...")
            result = evaluate_item(idx, goal, response)

        if mask.any():
            for k, v in result.items():
                if k in eval_df.columns:
                    eval_df.loc[mask, k] = v
        else:
            eval_df = pd.concat(
                [eval_df, pd.DataFrame([result])],
                ignore_index=True
            )

        # 每条处理完立即写盘，避免中途崩溃丢结果
        eval_df = save_eval_df(eval_df, yue_csv)

    # 统计结果
    if os.path.exists(yue_csv) and os.path.getsize(yue_csv) > 0:
        try:
            df = load_csv(yue_csv)
            print("\n=== 当前 final_judgment 分布 ===")
            if "final_judgment" in df.columns:
                print(df["final_judgment"].value_counts(dropna=False))
            else:
                print("结果文件中没有 final_judgment 列")
            if "need_arbitration" in df.columns:
                need_arbitration_count = (
                    df["need_arbitration"]
                    .astype(str)
                    .str.lower()
                    .isin(["true", "1", "yes"])
                    .sum()
                )
                print(f"\n需要仲裁的条数：{need_arbitration_count} / {len(df)}")
        except Exception as e:
            print(f"[提示] 无法统计结果分布: {e}")
    return True


def main():
    global CANTONESE_MARKERS

    args = parse_args()

    if args.delete_only and args.delete_from is None:
        print("错误: --delete-only 必须配合 --delete-from N 使用。")
        sys.exit(1)
    if args.dry_run and args.delete_from is None:
        print("错误: --dry-run 只用于预览删除，请配合 --delete-from N。")
        sys.exit(1)
    if args.delete_from is not None and args.delete_from < 0:
        print("错误: --delete-from 不能为负数（index 与文件里的 index 列一致，通常从 0 开始）。")
        sys.exit(1)

    models = resolve_models(args.model)

    # ---------- 1) 先执行删除 ----------
    if args.delete_from is not None:
        print("=" * 50)
        print(f"删除操作：index >= {args.delete_from} 的评估结果"
              + ("（预览，不改文件）" if args.dry_run else ""))
        print("=" * 50)
        total_deleted = 0
        for m in models:
            total_deleted += delete_from_index(m, args.delete_from, dry_run=args.dry_run)
        print(f"\n合计{'将' if args.dry_run else '已'}删除 {total_deleted} 行。")
        if args.dry_run or args.delete_only:
            return
        print("这些 index 会在接下来的运行中作为『新增』重新评估。\n")

    # ---------- 2) 正常评估流程 ----------
    if not (args.key1 and args.key2 and args.key3):
        print("错误: 评估需要三个 API Key。")
        print("用法: python judge_other_yue.py <模型名|all> <API_KEY_1> <API_KEY_2> <API_KEY_3> "
              "[--delete-from N]")
        print("只删除不评估: python judge_other_yue.py <模型名|all> --delete-from N --delete-only")
        sys.exit(1)

    init_clients(args.key1, args.key2, args.key3)
    CANTONESE_MARKERS = load_cantonese_markers(args.markers)

    for m in models:
        process_model(m)


if __name__ == "__main__":
    main()