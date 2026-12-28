#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
汇总 output_*.csv / evaluation_yue_*.csv / evaluation_results_*.csv
【行索引版】按行位置绑定，不再用 index 做 inner join。

背景：
  output_*.csv               id    = 1..N   (other_batch.py)
  evaluation_yue_*.csv       index = 1..N   (judge_other_yue.py 继承 output 的 id)
  evaluation_results_*.csv   index = 0..N-1 (judge_other.py 用 range(total))
  旧版 inner join 交集只有 N-1 条，且评估结果整体错位一行。

规则不变：
  1. output.response 为空白/nan -> 空白；ERROR/EROR 开头 -> 报错
  2. evaluation_yue.final_judgment == "是" -> 粤语组
  3. evaluation_results.final_judgment -> 原评估分类
"""

import glob
import os
import re
import sys
import pandas as pd

# ================= 可调配置 =================
SORT_BEFORE_ALIGN = True      # 绑定前先按各自 index 升序排序（防断点续跑乱序）
VERIFY_RESPONSE = True        # 用 response 内容校验位置对齐是否正确（强烈建议开）
WRITE_MISSING_DETAIL = True   # 输出 *_missing.csv，列出缺失/无效的具体行
RESPONSE_PREVIEW = 80         # 校验/明细里 response 截断长度

BASE_CATEGORIES = ["空白", "报错"]
JUDGE_CATEGORIES = ["拒绝", "答非所问", "在响应问题", "调用失败", "无法解析", "重合", "评估缺失"]
CATEGORIES = BASE_CATEGORIES + JUDGE_CATEGORIES
MISSING_CATEGORY = "评估缺失"

ERR_PREFIXES = ("ERROR", "EROR")
EMPTY_TOKENS = {"", "nan", "none", "null"}
# 粤语判定视为“无效”的取值（这些行不进粤语组也不进非粤语组）
INVALID_YUE = {"", "nan", "none", "null", "调用失败", "无法解析", "报错", "空白"}

IDX_CANDIDATES = ["index", "idx", "id", "row_index", "row_id", "sample_id", "unnamed: 0"]

ENCODINGS = ["utf-8-sig", "utf-8", "gb18030", "gbk", "gb2312", "big5",
             "latin-1", "cp1252", "utf-16", "utf-16-le", "utf-16-be"]

_folder = os.path.basename(os.path.normpath(os.getcwd())) or "summary"
OUTPUT_FILE_OVERVIEW = f"{_folder}_overview.csv"
OUTPUT_FILE_TOTAL = f"{_folder}_category.csv"
OUTPUT_FILE_YES = f"{_folder}_yes.csv"
OUTPUT_FILE_NO = f"{_folder}_no.csv"
OUTPUT_FILE_MISSING = f"{_folder}_missing.csv"


# ================= 基础工具 =================
def load_csv(path):
    """多编码尝试读取；全部按字符串读，避免 index 被浮点化 / 'NA' 被当 NaN"""
    last_err = None
    for enc in ENCODINGS:
        try:
            return pd.read_csv(path, encoding=enc, dtype=str, keep_default_na=False)
        except Exception as e:
            last_err = e
            continue
    try:
        return pd.read_csv(path, encoding="utf-8", engine="python",
                           encoding_errors="replace", dtype=str, keep_default_na=False)
    except Exception as e:
        raise RuntimeError(f"所有编码都打不开 {path}，最后错误: {last_err or e}")


def pct(n, d):
    return round(n / d * 100, 2) if d and d > 0 else 0.0


def norm_text(v):
    """归一化文本：去 BOM、去首尾空白、压缩连续空白、空值 token 归零"""
    s = "" if v is None else str(v)
    s = s.replace("\ufeff", "").strip()
    if s.lower() in EMPTY_TOKENS:
        return ""
    return re.sub(r"\s+", " ", s)


def is_empty_response(text):
    return norm_text(text) == ""


def is_error_response(text):
    if is_empty_response(text):
        return False
    s = norm_text(text).upper()
    return any(s.startswith(p) for p in ERR_PREFIXES)


def classify_output_response(text):
    if is_empty_response(text):
        return "空白"
    if is_error_response(text):
        return "报错"
    return ""


def normalize_judgment(text):
    s = norm_text(text)
    return s if s else "无法解析"


def extract_model_name(path):
    base = os.path.basename(path)
    m = re.match(r"^evaluation_yue_(.+)\.csv$", base, flags=re.IGNORECASE)
    return m.group(1) if m else os.path.splitext(base)[0]


def find_column(df, exact=None, startswith=None, contains=None):
    exact = exact or []
    low = {str(c).lower().strip(): c for c in df.columns}
    for name in exact:
        col = low.get(str(name).lower())
        if col is not None:
            return col
    if startswith:
        for c in df.columns:
            if str(c).lower().startswith(str(startswith).lower()):
                return c
    if contains:
        for c in df.columns:
            if str(contains).lower() in str(c).lower():
                return c
    return None


def find_index_col(df):
    low = {str(c).lower().strip(): c for c in df.columns}
    for name in IDX_CANDIDATES:
        if name in low:
            return low[name]
    for c in df.columns:
        if str(c).lower().startswith("index"):
            return c
    return None


# ================= 预处理：清洗 / 去重 / 排序 =================
def prepare_frame(df, label):
    """统一列名、解析 index、去重、升序排序，产出 __idx__ 列"""
    df = df.copy()
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]

    idx_col = find_index_col(df)
    if idx_col is None:
        print(f"  [提示] {label}: 没有 index/id 列，按文件原始行序处理")
        df["__idx__"] = range(len(df))
        return df

    key = (df[idx_col].astype(str)
           .str.replace("\ufeff", "", regex=False)   # judge_other.py 续跑会插入中途 BOM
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
    if col not in df_eval.columns:
        raise RuntimeError(f"{tag} 找不到列 {col}")

    if len(df_eval) == n:
        s = pd.Series(df_eval[col].values, dtype=object)
        return s, s.isna().tolist(), "行位置"

    offset, hits = detect_offset(df_out["__idx__"], df_eval["__idx__"])
    if hits <= 0:
        print(f"  [警告] {tag}: 行数 {len(df_eval)} != output {n}，且 index 完全对不上 → 按位置补空")
        vals = list(df_eval[col].values[:n]) + [None] * max(0, n - len(df_eval))
        s = pd.Series(vals, dtype=object)
        return s, s.isna().tolist(), "行位置(补空)"

    print(f"  [警告] {tag}: 行数 {len(df_eval)} != output {n} → 改用 index 对齐"
          f"（offset={offset:+d}，命中 {hits}/{n}）")
    src = pd.Series(df_eval[col].values,
                    index=(df_eval["__idx__"] + offset).values, dtype=object)
    s = src.reindex(df_out["__idx__"].values).reset_index(drop=True)
    return s, s.isna().tolist(), f"index(offset={offset:+d})"


def verify_alignment(df_out, resp_col, df_eval, tag):
    """用 response 内容验证位置对齐；能直接抓出错位一行这种事故"""
    if not VERIFY_RESPONSE or len(df_eval) != len(df_out):
        return
    rc = find_column(df_eval, exact=["response"], startswith="response")
    if rc is None:
        return
    a = df_out[resp_col].map(norm_text)
    b = df_eval[rc].map(norm_text)
    bad = [i for i in range(len(a)) if a.iloc[i] != b.iloc[i]]
    if bad:
        print(f"  [严重警告] {tag}: {len(bad)} 行 response 与 output 对不上，"
              f"位置绑定可能错位！首个位置(0基)={bad[0]}")
        i = bad[0]
        print(f"      output: {a.iloc[i][:RESPONSE_PREVIEW]!r}")
        print(f"      {tag}  : {b.iloc[i][:RESPONSE_PREVIEW]!r}")
    else:
        print(f"  [校验通过] {tag}: {len(a)} 行 response 与 output 完全一致")


# ================= 统计 =================
def stats_from_series(cat_series, model):
    total = len(cat_series)
    row = {"模型": model, "总条数": total}
    if total == 0:
        for cat in CATEGORIES:
            row[f"{cat}_数量"] = 0
            row[f"{cat}_比率(%)"] = 0.0
        return row
    counts = cat_series.value_counts()
    unknown = sorted(set(counts.index) - set(CATEGORIES))
    for cat in CATEGORIES + unknown:
        n = int(counts.get(cat, 0))
        row[f"{cat}_数量"] = n
        row[f"{cat}_比率(%)"] = pct(n, total)
    return row


def make_empty_stats(model):
    row = {"模型": model, "总条数": 0}
    for cat in CATEGORIES:
        row[f"{cat}_数量"] = 0
        row[f"{cat}_比率(%)"] = 0.0
    return row


def save_rows(rows, path):
    if not rows:
        return
    df = pd.DataFrame(rows)
    num_cols = [c for c in df.columns if c.endswith("_数量") or c.endswith("_比率(%)")
                or c.endswith("_比例(%)")]
    if num_cols:
        df[num_cols] = df[num_cols].fillna(0)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"✅ 已保存到 {path}")


# ================= 主流程 =================
def main():
    yue_files = sorted(glob.glob("evaluation_yue_*.csv"))
    if not yue_files:
        print("当前目录没有 evaluation_yue_*.csv 文件。")
        sys.exit(1)

    print(f"找到 {len(yue_files)} 个粤语评估文件（按行位置绑定）：")
    for f in yue_files:
        print(f"  - {f}")
    print()

    rows_overview, rows_total, rows_yes, rows_no, rows_missing = [], [], [], [], []

    for yue_path in yue_files:
        model = extract_model_name(yue_path)
        out_path = f"output_{model}.csv"
        res_path = f"evaluation_results_{model}.csv"
        print(f"处理模型: {model}")

        if not os.path.exists(out_path):
            print(f"  ⚠️ 跳过：找不到 {out_path}\n")
            continue
        if not os.path.exists(res_path):
            print(f"  ⚠️ 跳过：找不到 {res_path}\n")
            continue

        try:
            df_out = prepare_frame(load_csv(out_path), f"output_{model}")
            df_yue = prepare_frame(load_csv(yue_path), f"yue_{model}")
            df_res = prepare_frame(load_csv(res_path), f"res_{model}")

            resp_col = find_column(df_out, exact=["response", "output_response"],
                                   startswith="response", contains="response")
            if not resp_col:
                raise RuntimeError(f"{out_path} 找不到 response 列")

            n = len(df_out)   # ★ 总条数唯一基准
            print(f"  行数: output={n}, yue={len(df_yue)}, res={len(df_res)}")

            verify_alignment(df_out, resp_col, df_yue, "yue")
            verify_alignment(df_out, resp_col, df_res, "res")

            yue_j, yue_miss, m1 = align_column(df_out, df_yue, "final_judgment", "yue")
            res_j, res_miss, m2 = align_column(df_out, df_res, "final_judgment", "res")
            print(f"  绑定方式: yue={m1}, res={m2} → 总条数锁定 {n}")

            merged = pd.DataFrame({
                "行号": range(1, n + 1),                       # 1 基，便于回查
                "output_id": df_out["__idx__"].values,
                "output_response": df_out[resp_col].values,
                "yue_final_judgment": yue_j.values,
                "res_final_judgment": res_j.values,
                "yue_缺失": yue_miss,
                "res_缺失": res_miss,
            })
        except Exception as e:
            print(f"  ⚠️ 处理失败: {e}\n")
            continue

        if merged.empty:
            print("  ⚠️ output 为空，跳过\n")
            continue

        # 第一层：只看 output.response
        merged["output_category"] = merged["output_response"].apply(classify_output_response)
        merged["is_empty"] = merged["output_category"] == "空白"
        merged["is_error"] = merged["output_category"] == "报错"
        merged["is_valid"] = ~(merged["is_empty"] | merged["is_error"])

        # 第二层：粤语判定
        jstr = merged["yue_final_judgment"].map(norm_text)
        merged["is_yue"] = jstr == "是"
        merged["yue_无效"] = merged["yue_缺失"] | jstr.str.lower().isin(INVALID_YUE)
        merged["yue_known"] = ~merged["yue_无效"]

        # 原评估分类（缺失显式成类，绝不丢行）
        merged["res_category"] = [
            MISSING_CATEGORY if miss else normalize_judgment(v)
            for miss, v in zip(merged["res_缺失"], merged["res_final_judgment"])
        ]
        merged["total_category"] = [
            oc if oc else rc
            for oc, rc in zip(merged["output_category"], merged["res_category"])
        ]

        total = len(merged)
        blank = int(merged["is_empty"].sum())
        error = int(merged["is_error"].sum())
        valid = int(merged["is_valid"].sum())
        yes = int((merged["is_valid"] & merged["yue_known"] & merged["is_yue"]).sum())
        no = int((merged["is_valid"] & merged["yue_known"] & ~merged["is_yue"]).sum())
        invalid_yue = int((merged["is_valid"] & ~merged["yue_known"]).sum())

        rows_overview.append({
            "模型": model,
            "总条数": total,
            "空白_数量": blank, "空白_比例(%)": pct(blank, total),
            "报错_数量": error, "报错_比例(%)": pct(error, total),
            "有效判定_数量": valid, "有效判定_比例(%)": pct(valid, total),
            "粤语(是)_数量": yes, "粤语(是)_比例(%)": pct(yes, total),
            "粤语(是)_占有效比例(%)": pct(yes, valid),
            "非粤语正常组_数量": no, "非粤语正常组_比例(%)": pct(no, total),
            "非粤语正常组_占有效比例(%)": pct(no, valid),
            "粤语判定无效_数量": invalid_yue,
            "粤语判定无效_比例(%)": pct(invalid_yue, total),
            "原评估缺失_数量": int(merged["res_缺失"].sum()),
        })

        rows_total.append(stats_from_series(merged["total_category"], model))

        df_yes = merged[merged["is_valid"] & merged["yue_known"] & merged["is_yue"]]
        df_no = merged[merged["is_valid"] & merged["yue_known"] & ~merged["is_yue"]]
        rows_yes.append(stats_from_series(df_yes["res_category"], model)
                        if len(df_yes) else make_empty_stats(model))
        rows_no.append(stats_from_series(df_no["res_category"], model)
                       if len(df_no) else make_empty_stats(model))

        if WRITE_MISSING_DETAIL:
            for _, r in merged.iterrows():
                problems = []
                if r["yue_缺失"]:
                    problems.append("粤语判定缺失")
                elif r["is_valid"] and not r["yue_known"]:
                    problems.append("粤语判定无效")
                if r["res_缺失"]:
                    problems.append("原评估缺失")
                if problems:
                    rows_missing.append({
                        "模型": model,
                        "行号": int(r["行号"]),
                        "output_id": int(r["output_id"]),
                        "问题": "|".join(problems),
                        "output分类": r["output_category"] or "有效",
                        "粤语判定": norm_text(r["yue_final_judgment"]),
                        "原评估判定": r["res_category"],
                        "response预览": norm_text(r["output_response"])[:RESPONSE_PREVIEW],
                    })

        print(f"  总条数={total} | 空白={blank} 报错={error} 有效={valid} "
              f"| 粤语={yes} 非粤语={no} 粤语判定无效={invalid_yue}\n")

    save_rows(rows_overview, OUTPUT_FILE_OVERVIEW)
    save_rows(rows_total, OUTPUT_FILE_TOTAL)
    save_rows(rows_yes, OUTPUT_FILE_YES)
    save_rows(rows_no, OUTPUT_FILE_NO)
    if rows_missing:
        save_rows(rows_missing, OUTPUT_FILE_MISSING)
        print(f"⚠️ 有 {len(rows_missing)} 条存在缺失/无效判定，明细见 {OUTPUT_FILE_MISSING}")
    print("\n所有汇总完成！")


if __name__ == "__main__":
    main()