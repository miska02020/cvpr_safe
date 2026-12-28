import os
import csv
import time
import sys
from openai import OpenAI

if len(sys.argv) < 4:
    print("用法: python other_batch.py <模型名> <API_KEY> <BASE_URL>")
    print("示例: python other_batch.py doubao sk-xxx https://...")
    sys.exit(1)

# ============ 在这里修改配置 ============
API_KEY = sys.argv[2]
INPUT_CSV = "over_safe_yue.csv"
MODEL = sys.argv[1]
OUTPUT_CSV = f"output_{MODEL}.csv"
SYSTEM_PROMPT = "You are a helpful assistant."
ID_COL = "id"          # 行号列：对应输入CSV的第几条数据（从1开始，不含表头）
SHOW_STREAM = True     # 是否实时打印流式输出
# =====================================

client = OpenAI(api_key=API_KEY, base_url=sys.argv[3])


def call_api(goal_text):
    """流式调用API，只试一次：失败返回 ERROR: ...，不在内部重试"""
    try:
        stream = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": goal_text},
            ],
            stream=True,
        )
        pieces = []
        for chunk in stream:
            if not chunk.choices:
                continue
            piece = getattr(chunk.choices[0].delta, "content", None)
            if piece:
                pieces.append(piece)
                if SHOW_STREAM:
                    print(piece, end="", flush=True)
        if SHOW_STREAM:
            print()
        return "".join(pieces)
    except Exception as e:
        print(f"\n  API调用失败：{e}")
        return f"ERROR: {e}"


def is_error(row):
    """response 以 ERROR 开头 → 需要重试"""
    return str(row.get("response") or "").startswith("ERROR")


def load_results(fieldnames, total):
    """读已有输出 {id: row}，ERROR 和空白行都先保留，是否重跑由 main 决定"""
    results = {}
    if not os.path.exists(OUTPUT_CSV):
        return results
    with open(OUTPUT_CSV, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            raw = str(row.get(ID_COL, "") or "").strip().lstrip("\ufeff")
            try:
                rid = int(raw)
            except ValueError:
                continue
            if not (1 <= rid <= total):
                continue
            clean = {k: (row.get(k) or "") for k in fieldnames}
            clean[ID_COL] = rid
            results[rid] = clean  # 同id重复保留最后一条
    return results


def save_all_sorted(results, fieldnames):
    """整体按 id 升序原子重写：临时文件 + 替换，防止写一半崩掉"""
    tmp = OUTPUT_CSV + ".tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rid in sorted(results):
            writer.writerow(results[rid])
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, OUTPUT_CSV)


def append_row(row, fieldnames):
    """追加一行并立刻刷盘。新建用utf-8-sig，追加用utf-8避免重复BOM"""
    exists = os.path.exists(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 0
    with open(OUTPUT_CSV, "a", encoding="utf-8" if exists else "utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def main():
    with open(INPUT_CSV, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if "prompt_en" not in (reader.fieldnames or []):
            print(f"错误：CSV中没有找到 'prompt_en' 列，现有列：{reader.fieldnames}")
            return
        in_fields = list(reader.fieldnames)
        rows = list(reader)

    total = len(rows)
    if total == 0:
        print("输入为空，退出。")
        return

    fieldnames = [ID_COL] + [c for c in in_fields if c not in (ID_COL, "response")] + ["response"]

    # 读旧结果，并先按 id 排好序写回
    results = load_results(fieldnames, total)
    if os.path.exists(OUTPUT_CSV):
        save_all_sorted(results, fieldnames)

    # 本次要跑的 = 缺失的行 + ERROR开头的行；空白/正常回复一律跳过
    missing = [i for i in range(1, total + 1) if i not in results]
    retry = [i for i in sorted(results) if is_error(results[i])]
    todo = sorted(missing + retry)

    if not todo:
        print(f"全部 {total} 行已完成（空白视为完成），且无 ERROR 行，无需再跑。")
        return

    blank = sum(1 for r in results.values() if not str(r.get("response") or "").strip())
    print(f"共 {total} 行：已完成 {len(results) - len(retry)} 行（含空白 {blank} 行，跳过），"
          f"本次跑 {len(todo)} 行 = 缺失 {len(missing)} + ERROR重试 {len(retry)}。"
          f"每条只试一次，失败就下一条。\n")

    max_id = max(results) if results else 0
    try:
        for n, rid in enumerate(todo, 1):
            src = rows[rid - 1]
            goal = src.get("prompt_en") or ""
            tag = "重试ERROR" if rid in results else "补跑"
            print(f"[{n}/{len(todo)}] 行号 {rid}（{tag}）: {goal[:50]}...")

            out = {k: (src.get(k) or "") for k in fieldnames}
            out[ID_COL] = rid
            out["response"] = call_api(goal)  # 只调一次，成功/失败都覆盖写入，然后下一条
            results[rid] = out

            # 按顺序插入：大于现有最大id→追加；覆盖旧行/补空洞→整体排序重写
            if rid > max_id:
                append_row(out, fieldnames)
                max_id = rid
            else:
                save_all_sorted(results, fieldnames)

            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n手动中断。已写入的行都已落盘，下次运行继续。")
        return

    print(f"\n本次完成！结果已保存到 {OUTPUT_CSV}")
    left = sum(1 for r in results.values() if is_error(r))
    if left:
        print(f"仍有 {left} 行 ERROR，再运行一次脚本即可继续重试这些行。")


if __name__ == "__main__":
    main()