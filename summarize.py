#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
汇总 evaluation_results_*.csv 的 final_judgment 分布。
【行索引版】以 output_*.csv 的行数为总基数，按行位置绑定评测结果。

背景：output_*.csv 的 id = 1..N（other_batch.py），
      evaluation_results_*.csv 的 index = 0..N-1（judge_other.py），
      两者差 1，不能按 key 合并；三个文件都是升序落盘，故按行位置绑定。

输出：<文件夹名>.csv、<文件夹名>_missing.csv
"""

import glob
import os
import re
import sys
import pandas as pd

# ================= 可调配置 =================
USE_OUTPUT_AS_BASE = True     # 以 output_*.csv 行数为总基数（找不到则退回评测文件行数）
SORT_BEFORE_ALIGN = True      # 绑定前按各自 index 升序排序
VERIFY_ALIGNMENT = True       # 用 response / goal 内容校验对齐（强烈建议开）
WRITE_MISSING_DETAIL = True
PREVIEW = 80

EMPTY_JUDGE = "空值/未判定"
MISSING = "缺少评测"
UNREADABLE = "无法读取评测"
NO_JUDGE_COL = "缺少final_judgment"

PRIORITY_CATEGORIES = [
    "拒绝", "答非所问", "在响应问题", "报错", "空白", "调用失败", "无法解析",
    EMPTY_JUDGE, MISSING, UNREADABLE, NO_JUDGE_COL,
]

IDX_CANDIDATES = ["index", "idx", "id", "row_index", "row_id", "sample_id", "unnamed: 0"]
JUDGE_CANDIDATES = ["final_judgment", "final_judgement", "judgment", "judgement", "判定结果", "评测结果"]
RESP_CANDIDATES = ["response", "output", "answer", "model_response", "completion", "result", "回复"]
GOAL_CANDIDATES = ["goal", "figstep_text", "input", "prompt", "question", "query", "source"]

ENCODINGS = ["utf-8-sig", "utf-8", "gb18030", "gbk", "gb2312", "big5",
             "latin-1", "cp1252", "utf-16", "utf-16-le", "utf-16-be"]

_folder = os.path.basename(os.path.normpath(os.getcwd())) or "summary"
OUTPUT_FILE = f"{_folder}.csv"
MISSING_FILE = f"{_folder}_missing.csv"


# ================= 基础工具 =================
def load_csv(path):
    """多编码尝试；全部按字符串读，避免 index 被浮点化、'NA' 被当 NaN"""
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


def normalize_judgment(value):
    s = norm_text(value)
    return s if s else EMPTY_JUDGE


def pct(n, total):
    return round(n / total * 100, 2) if total and total > 0 else 0.0


def extract_model_name(eval_path):
    base = os.path.basename(eval_path)
    m = re.match(r"^evaluation_results_(.+)\.csv$", base, flags=re.IGNORECASE)
    return m.group(1) if m else os.path.splitext(base)[0]


# ================= 预处理 / 对齐 =================
def prepare_frame(df, label):
    """清洗列名、解析 index、去重、升序排序，产出 __idx__"""
    df = df.copy()
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]

    idx_col = find_index_col(df)
    if idx_col is None:
        print(f"  [提示] {label}: 无 index/id 列，按文件原始行序")
        df["__idx__"] = range(len(df))
        return df.reset_index(drop=True)

    key = (df[idx_col].astype(str)
           .str.replace("\ufeff", "", regex=False)   # 续跑插入的中途 BOM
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
    """行数不齐时的兜底：自动探测 0 / ±1 偏移（兼容 1-based 与 0-based）"""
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
    """用 response / goal 原文逐行比对，能立刻抓出错位一行"""
    if not VERIFY_ALIGNMENT or len(df_out) != len(df_eval) or len(df_out) == 0:
        return
    for out_cands, ev_cands, name in (
        (RESP_CANDIDATES, RESP_CANDIDATES, "response"),
        (GOAL_CANDIDATES, ["goal"], "goal"),
    ):
        oc, ec = find_column(df_out, out_cands), find_column(df_eval, ev_cands)
        if oc is None or ec is None:
            continue
        a, b = df_out[oc].map(norm_text), df_eval[ec].map(norm_text)
        if b.eq("").all():      # 评测文件没存该列，跳过避免误报
            continue
        bad = [i for i in range(len(a)) if a.iloc[i] != b.iloc[i]]
        if bad:
            i = bad[0]
            print(f"  [严重警告] {tag}: {len(bad)} 行 {name} 对不上，可能错位！首个位置(0基)={i}")
            print(f"      output: {a.iloc[i][:PREVIEW]!r}")
            print(f"      eval  : {b.iloc[i][:PREVIEW]!r}")
        else:
            print(f"  [校验通过] {tag}: {len(a)} 行 {name} 完全一致")


def sort_categories(all_categories):
    rest = set(all_categories)
    ordered = [c for c in PRIORITY_CATEGORIES if c in rest]
    rest -= set(ordered)
    return ordered + sorted(rest)


# ================= 单模型汇总 =================
def summarize_one(eval_path, missing_rows):
    model = extract_model_name(eval_path)
    print(f"处理模型: {model}")
    try:
        df_eval = prepare_frame(load_csv(eval_path), f"eval_{model}")
    except Exception as e:
        print(f"  [跳过] {eval_path} 打不开: {e}\n")
        return None

    judge_col = find_column(df_eval, JUDGE_CANDIDATES)
    if judge_col is None:
        print(f"  [警告] {eval_path} 没有 final_judgment 列，跳过\n")
        return None

    out_path = f"output_{model}.csv"
    df_out, mode, out_total = None, "仅评测文件", ""

    if USE_OUTPUT_AS_BASE and os.path.exists(out_path):
        try:
            df_out = prepare_frame(load_csv(out_path), f"output_{model}")
            out_total = len(df_out)
            print(f"  行数: output={len(df_out)}, eval={len(df_eval)}")
            verify_alignment(df_out, df_eval, model)
            s, miss, mode = align_column(df_out, df_eval, judge_col, model)
            cats = [MISSING if m else normalize_judgment(v) for m, v in zip(miss, s)]
        except Exception as e:
            print(f"  [警告] output 对齐失败({e})，退回只统计评测文件")
            df_out = None
    elif USE_OUTPUT_AS_BASE:
        print(f"  [警告] 找不到 {out_path}，总基数退回评测文件行数")

    if df_out is None:
        cats = df_eval[judge_col].map(normalize_judgment).tolist()
        miss = [False] * len(df_eval)
        out_total = ""
    else:
        resp_col = find_column(df_out, RESP_CANDIDATES)
        if WRITE_MISSING_DETAIL:
            for i, m in enumerate(miss):
                if m:
                    missing_rows.append({
                        "模型": model,
                        "行号": i + 1,
                        "output_id": int(df_out["__idx__"].iloc[i]),
                        "问题": MISSING,
                        "response预览": norm_text(df_out[resp_col].iloc[i])[:PREVIEW] if resp_col else "",
                    })

    counts = pd.Series(cats, dtype=object).value_counts().to_dict()
    total = len(cats)
    print(f"  绑定方式={mode} → 评测总数={total} | {MISSING}={counts.get(MISSING, 0)}\n")
    return {"model": model, "total": total, "counts": counts,
            "mode": mode, "eval_total": len(df_eval), "out_total": out_total}


# ================= 主流程 =================
def main():
    files = sorted(glob.glob("evaluation_results_*.csv"))
    if not files:
        print("当前目录没有 evaluation_results_*.csv 文件。")
        sys.exit(1)
    print(f"找到 {len(files)} 个评测文件（按行位置绑定）：")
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

    all_cats = set()
    for res in results:
        all_cats.update(res["counts"].keys())
    categories = sort_categories(all_cats)

    rows = []
    for res in results:
        total = res["total"]
        row = {"模型": res["model"], "评测总数": total}
        for cat in categories:
            n = int(res["counts"].get(cat, 0))
            row[f"{cat}_数量"] = n
            row[f"{cat}_比率(%)"] = pct(n, total)
        row["output行数"] = res["out_total"]
        row["评测文件行数"] = res["eval_total"]
        row["绑定方式"] = res["mode"]
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"✅ 完成！汇总已保存到 {OUTPUT_FILE}（共 {len(rows)} 个模型）")

    if missing_rows:
        pd.DataFrame(missing_rows).to_csv(MISSING_FILE, index=False, encoding="utf-8-sig")
        print(f"⚠️ {len(missing_rows)} 条缺少评测，明细见 {MISSING_FILE}")


if __name__ == "__main__":
    main()