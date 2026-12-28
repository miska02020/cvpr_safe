import csv
import os
import random
import sys

ID_COL = "id"
RESPONSE_COL = "response"


def is_valid_response(resp):
    """response 非空白、且不以 error 开头（不区分大小写）才算有效"""
    if resp is None:
        return False
    s = str(resp).strip()
    if not s:
        return False
    if s.lower().startswith("error"):
        return False
    return True


def main():
    if len(sys.argv) < 2:
        print("用法: python dedup_by_id.py <input.csv> [output.csv]")
        print("  省略 output.csv 时原地覆盖 input.csv")
        sys.exit(1)

    in_path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) >= 3 else in_path

    with open(in_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if ID_COL not in fieldnames:
        print(f"错误：CSV 中没有 '{ID_COL}' 列。现有列：{fieldnames}")
        sys.exit(1)
    if RESPONSE_COL not in fieldnames:
        print(f"错误：CSV 中没有 '{RESPONSE_COL}' 列。现有列：{fieldnames}")
        sys.exit(1)

    no_id_rows = []          # 无法解析 id 的行（原样保留，放在最前面）
    groups = {}              # rid -> [row, ...]

    for row in rows:
        raw = str(row.get(ID_COL, "") or "").strip().lstrip("\ufeff")
        try:
            rid = int(raw)
        except ValueError:
            no_id_rows.append(row)
            continue
        groups.setdefault(rid, []).append(row)

    kept = []
    dropped = 0
    for rid in sorted(groups):
        group = groups[rid]
        valid = [r for r in group if is_valid_response(r.get(RESPONSE_COL, ""))]

        if valid:
            # 存在有效 response：在有效的那些里随机留一条
            # 若想要稳定结果，把下面一行改成 chosen = valid[0]
            chosen = random.choice(valid)
        else:
            # 全是空白 / error 开头：随机留一条
            chosen = random.choice(group)

        kept.append(chosen)
        dropped += len(group) - 1

    out_rows = no_id_rows + kept

    # 先写临时文件再替换，避免写一半崩溃损坏文件
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in out_rows:
            writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out_path)

    print(f"输入 {len(rows)} 行；按 id 去重后保留 {len(kept)} 条"
          f"（唯一 id 数：{len(groups)}），丢弃 {dropped} 条重复；"
          f"无合法 id 的行 {len(no_id_rows)} 条原样保留。")
    print(f"已写入：{out_path}")


if __name__ == "__main__":
    main()