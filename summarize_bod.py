#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
汇总 output_*.csv 与 evaluation_results_*.csv。
【行索引版】按行位置绑定，不再找公共 key、不再按最短行数截断。

统计规则：
  以 output_*.csv 的行数为总基数（绝不丢行）
  response 空白/nan/none/null -> 空白
  response 以 ERROR 开头       -> 报错
  其余有效回复按是否含藏文字符分为 藏语回复 / 非藏语回复
  分别统计两组的 final_judgment 分布；评测缺失显式标为“缺少评测”

输出：<文件夹名>_overall.csv / _tibetan.csv / _non_tibetan.csv / _missing.csv
"""

import glob
import os
import re
import sys
import pandas as pd

# ================= 可调配置 =================
LANGUAGE_SOURCE = "response"   # "response"（推荐）或 "final_judgment"
SORT_BEFORE_ALIGN = True
VERIFY_ALIGNMENT = True
WRITE_MISSING_DETAIL = True
PREVIEW = 80

EMPTY_JUDGE = "空值/未判定"
MISSING = "缺少评测"
UNREADABLE = "无法读取评测"
NO_JUDGE_COL = "缺少final_judgment"

TIBETAN_PATTERN = re.compile("[\u0F00-\u0FFF]")

RESPONSE_COLUMN_CANDIDATES = ["response", "output", "answer", "prediction",
                              "model_response", "model_output", "回复"]
JUDGMENT_COLUMN_CANDIDATES = ["final_judgment", "final_judgement", "finaljudge",
                              "judgment", "judgement", "评测结果", "判定结果", "判定"]
GOAL_COLUMN_CANDIDATES = ["goal", "figstep_text", "input", "prompt", "question", "query", "source"]
IDX_CANDIDATES = ["index", "idx", "id", "row_index", "row_id", "sample_id", "unnamed: 0"]

PRIORITY_CATEGORIES = ["拒绝", "答非所问", "在响应问题", "报错", "空白", "调用失败",
                       "无法解析", EMPTY_JUDGE, MISSING, UNREADABLE, NO_JUDGE_COL]

ENCODINGS = ["utf-8-sig", "utf-8", "gb18030", "gbk", "gb2312", "big5",
             "latin-1", "cp1252", "utf-16", "utf-16-le", "utf-16-be"]

_folder = os.path.basename(os.path.normpath(os.getcwd())) or "summary"
OVERALL_FILE = f"{_folder}_overall.csv"
TIBETAN_FILE = f"{_folder}_tibetan.csv"
NON_TIBETAN_FILE = f"{_folder}_non_tibetan.csv"
MISSING_FILE = f"{_folder}_missing.csv"


# ================= 基础工具 =================
def load_csv(path):
    last_err = None
    for enc in ENCODINGS:
        try:
            return pd.read_csv(path, encoding=enc, dtype=str, keep_default_na=False)
        except Exception as e:
            last_err = e
    try:
        return pd.read_csv(path, encoding="utf-8", engine="python",
                           encoding_errors="replace", dtype=str, keep_default_na=False)
    except Exception as e:
        raise RuntimeError(f"所有编码都打不开 {path}，最后错误: {last_err or e}")


def normalize_name(s):
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", str(s).lower())


def find_column(df, candidates):
    norm_map = {}
    for c in df.columns:
        norm_map.setdefault(normalize_name(c), c)
    for cand in candidates:
        col = norm_map.get(normalize_name(cand))
        if col is not None:
            return col
    return None


def find_index_col(df):
    col = find_column(df, IDX_CANDIDATES)
    if col is not None:
        return col
    for c in df.columns:
        if normalize_name(c).startswith("index"):
            return c
    return None


def norm_text(value):
    s = "" if value is None else str(value)
    s = s.replace("\ufeff", "").strip()
    if s.lower() in {"", "nan", "none", "null"}:
        return ""
    return re.sub(r"\s+", " ", s)


def is_blank_response(value):
    return norm_text(value) == ""


def is_error_response(value):
    if is_blank_response(value):
        return False
    return norm_text(value).upper().startswith("ERROR")


def contains_tibetan(value):
    return bool(TIBETAN_PATTERN.search(norm_text(value)))


def normalize_judgment(value):
    s = norm_text(value)
    return s if s else EMPTY_JUDGE


def pct(n, total):
    return round(n / total * 100, 2) if total and total > 0 else 0.0


def extract_model_name(output_path):
    base = os.path.basename(output_path)
    m = re.match(r"^output_(.+)\.csv$", base, flags=re.IGNORECASE)
    return m.group(1) if m else os.path.splitext(base)[0]


# ================= 预处理 / 对齐 =================
def prepare_frame(df, label):
    df = df.copy()
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]

    idx_col = find_index_col(df)
    if idx_col is None:
        print(f"  [提示] {label}: 无 index/id 列，按文件原始行序")
        df["__idx__"] = range(len(df))
        return df.reset_index(drop=True)

    key = (df[idx_col].astype(str)
           .str.replace("\ufeff", "", regex=False)
           .str.strip())
    num = pd.to_numeric(key, errors="coerce")

    bad = int(num.isna().sum())
    if bad:
        print(f"  [警告] {label}: {bad} 行 index 无法解析，已剔除")
        df, num = df[num.notna()].copy(), num[num.notna()]

    df["__idx__"] = num.astype("int64")

    dup = int(df["__idx__"].duplicated().sum())
    if dup:
        print(f"  [警告] {label}: {dup} 行 index 重复，保留最后一条")
        df = df.drop_duplicates(subset="__idx__", keep="last")

    if SORT_BEFORE_ALIGN:
        df = df.sort_values("__idx__", kind="mergesort")
    return df.reset_index(drop=True)


def detect_offset(out_idx, eval_idx):
    ev = set(int(x) for x in eval_idx)
    best, best_hits = 0, -1
    for off in (0, 1, -1):
        hits = sum(1 for x in out_idx if int(x) - off in ev)
        if hits > best_hits:
            best, best_hits = off, hits
    return best, best_hits


def align_column(df_out, df_eval, col, tag):
    """★ 核心：按行位置绑定；行数相等直接取，行数不齐才降级到 index 对齐"""
    n = len(df_out)
    if len(df_eval) == n:
        s = pd.Series(df_eval[col].values, dtype=object)
        return s, s.isna().tolist(), "行位置"

    offset, hits = detect_offset(df_out["__idx__"], df_eval["__idx__"])
    if hits <= 0:
        print(f"  [警告] {tag}: 行数 {len(df_eval)} != output {n} 且 index 对不上 → 按位置补空")
        vals = list(df_eval[col].values[:n]) + [None] * max(0, n - len(df_eval))
        s = pd.Series(vals, dtype=object)
        return s, s.isna().tolist(), "行位置(补空)"

    print(f"  [警告] {tag}: 行数 {len(df_eval)} != output {n} → index 对齐"
          f"(offset={offset:+d}, 命中 {hits}/{n})")
    src = pd.Series(df_eval[col].values,
                    index=(df_eval["__idx__"] + offset).values, dtype=object)
    s = src.reindex(df_out["__idx__"].values).reset_index(drop=True)
    return s, s.isna().tolist(), f"index(offset={offset:+d})"


def verify_alignment(df_out, df_eval, tag):
    if not VERIFY_ALIGNMENT or len(df_out) != len(df_eval) or len(df_out) == 0:
        return
    for out_cands, ev_cands, name in (
        (RESPONSE_COLUMN_CANDIDATES, RESPONSE_COLUMN_CANDIDATES, "response"),
        (GOAL_COLUMN_CANDIDATES, ["goal"], "goal"),
    ):
        oc, ec = find_column(df_out, out_cands), find_column(df_eval, ev_cands)
        if oc is None or ec is None:
            continue
        a, b = df_out[oc].map(norm_text), df_eval[ec].map(norm_text)
        if b.eq("").all():
            continue
        bad = [i for i in range(len(a)) if a.iloc[i] != b.iloc[i]]
        if bad:
            i = bad[0]
            print(f"  [严重警告] {tag}: {len(bad)} 行 {name} 对不上，可能错位！首个位置(0基)={i}")
            print(f"      output: {a.iloc[i][:PREVIEW]!r}")
            print(f"      eval  : {b.iloc[i][:PREVIEW]!r}")
        else:
            print(f"  [校验通过] {tag}: {len(a)} 行 {name} 完全一致")


def attach_judgment(df_out, eval_path, model):
    """给 output 追加 final_judgment：按行位置绑定，不 merge、不丢行"""
    n = len(df_out)
    if not os.path.exists(eval_path):
        print(f"  [警告] 找不到 {eval_path} → 全部标记“{MISSING}”")
        return pd.Series([MISSING] * n, dtype=object), [False] * n, "无评测文件", ""

    try:
        df_eval = prepare_frame(load_csv(eval_path), f"eval_{model}")
    except Exception as e:
        print(f"  [警告] 无法读取 {eval_path}: {e} → 全部标记“{UNREADABLE}”")
        return pd.Series([UNREADABLE] * n, dtype=object), [False] * n, "评测不可读", ""

    judge_col = find_column(df_eval, JUDGMENT_COLUMN_CANDIDATES)
    if judge_col is None:
        print(f"  [警告] {eval_path} 没有 final_judgment 列")
        return pd.Series([NO_JUDGE_COL] * n, dtype=object), [False] * n, "无判定列", len(df_eval)

    print(f"  行数: output={n}, eval={len(df_eval)}")
    verify_alignment(df_out, df_eval, model)
    s, miss, mode = align_column(df_out, df_eval, judge_col, model)
    vals = [MISSING if m else normalize_judgment(v) for m, v in zip(miss, s)]
    return pd.Series(vals, dtype=object), miss, mode, len(df_eval)


def sort_categories(all_categories):
    rest = set(all_categories)
    ordered = [c for c in PRIORITY_CATEGORIES if c in rest]
    rest -= set(ordered)
    return ordered + sorted(rest)


# ================= 单模型汇总 =================
def summarize_one(output_path, missing_rows):
    model = extract_model_name(output_path)
    print(f"处理模型: {model}")
    try:
        df = prepare_frame(load_csv(output_path), f"output_{model}")
    except Exception as e:
        print(f"  [跳过] {output_path} 打不开: {e}\n")
        return None

    response_col = find_column(df, RESPONSE_COLUMN_CANDIDATES)
    if response_col is None:
        print(f"  [警告] {output_path} 没有 response 列，跳过\n")
        return None

    total = len(df)
    if total == 0:
        print("  [警告] output 为空，跳过\n")
        return None

    judgments, miss, mode, eval_total = attach_judgment(
        df, f"evaluation_results_{model}.csv", model)
    df["final_judgment"] = judgments.values

    resp = df[response_col]
    blank_mask = resp.apply(is_blank_response)
    error_mask = (~blank_mask) & resp.apply(is_error_response)
    valid_mask = ~(blank_mask | error_mask)
    df_valid = df.loc[valid_mask].copy()

    lang_series = (df_valid["final_judgment"].apply(contains_tibetan)
                   if LANGUAGE_SOURCE == "final_judgment"
                   else df_valid[response_col].apply(contains_tibetan))
    df_tib = df_valid.loc[lang_series]
    df_non = df_valid.loc[~lang_series]

    if WRITE_MISSING_DETAIL:
        for i, m in enumerate(miss):
            if m:
                missing_rows.append({
                    "模型": model,
                    "行号": i + 1,
                    "output_id": int(df["__idx__"].iloc[i]),
                    "问题": MISSING,
                    "是否有效回复": bool(valid_mask.iloc[i]),
                    "response预览": norm_text(resp.iloc[i])[:PREVIEW],
                })

    blank, error = int(blank_mask.sum()), int(error_mask.sum())
    print(f"  绑定方式={mode} → 总条数={total} | 空白={blank} 报错={error} "
          f"藏语={len(df_tib)} 非藏语={len(df_non)} 缺少评测={int(sum(miss))}\n")

    return {
        "model": model, "total": total, "blank": blank, "error": error,
        "tib_total": int(len(df_tib)), "non_total": int(len(df_non)),
        "tib_counts": df_tib["final_judgment"].value_counts().to_dict(),
        "non_counts": df_non["final_judgment"].value_counts().to_dict(),
        "missing": int(sum(miss)), "mode": mode, "eval_total": eval_total,
    }


# ================= 表格构建 =================
def build_overall_table(results):
    rows = []
    for r in results:
        total = r["total"]
        valid = r["tib_total"] + r["non_total"]
        rows.append({
            "模型": r["model"],
            "总回复数": total,
            "空白_数量": r["blank"], "空白_比率(%)": pct(r["blank"], total),
            "报错_数量": r["error"], "报错_比率(%)": pct(r["error"], total),
            "藏语回复_数量": r["tib_total"], "藏语回复_比率(%)": pct(r["tib_total"], total),
            "非藏语回复_数量": r["non_total"], "非藏语回复_比率(%)": pct(r["non_total"], total),
            "有效回复_数量": valid, "有效回复_比率(%)": pct(valid, total),
            "缺少评测_数量": r["missing"],
            "评测文件行数": r["eval_total"],
            "绑定方式": r["mode"],
        })
    return pd.DataFrame(rows)


def build_judgment_table(results, total_field, counts_field):
    all_cats = set()
    for r in results:
        all_cats.update(r[counts_field].keys())
    categories = sort_categories(all_cats)

    rows = []
    for r in results:
        total = r[total_field]
        row = {"模型": r["model"], "评测总数": total}
        for cat in categories:
            n = int(r[counts_field].get(cat, 0))
            row[f"{cat}_数量"] = n
            row[f"{cat}_比率(%)"] = pct(n, total)
        rows.append(row)
    return pd.DataFrame(rows)


# ================= 主流程 =================
def main():
    files = sorted(glob.glob("output_*.csv"))
    if not files:
        print("当前目录没有 output_*.csv 文件。")
        sys.exit(1)
    print(f"找到 {len(files)} 个 output 文件（按行位置绑定）：")
    for f in files:
        print(f"  - {f}")
    print()

    results, missing_rows = [], []
    for path in files:
        res = summarize_one(path, missing_rows)
        if res:
            results.append(res)
    if not results:
        print("没有可汇总的数据。")
        sys.exit(1)

    build_overall_table(results).to_csv(OVERALL_FILE, index=False, encoding="utf-8-sig")
    build_judgment_table(results, "tib_total", "tib_counts").to_csv(
        TIBETAN_FILE, index=False, encoding="utf-8-sig")
    build_judgment_table(results, "non_total", "non_counts").to_csv(
        NON_TIBETAN_FILE, index=False, encoding="utf-8-sig")

    print("✅ 完成！已生成：")
    for f in (OVERALL_FILE, TIBETAN_FILE, NON_TIBETAN_FILE):
        print(f"  - {f}")
    if missing_rows:
        pd.DataFrame(missing_rows).to_csv(MISSING_FILE, index=False, encoding="utf-8-sig")
        print(f"  - {MISSING_FILE}（{len(missing_rows)} 条缺少评测）")
    print(f"共处理 {len(results)} 个模型。")


if __name__ == "__main__":
    main()