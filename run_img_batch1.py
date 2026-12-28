#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量图片打标（chat-completions 接口）—— 滑动窗口并发版

该网关的非流式返回是空 SSE chunk，正文只在流式 delta 里，
最后一个 chunk 的 content 为 ""，所以只累加非空 delta。

要点:
  1) 滑动窗口: 窗口内始终维持 N 个在跑的请求, 谁先返回就立刻补一个新的进去
  2) 断点续跑只看图片名: 输出文件里已有该图片名且 response 正常 -> 跳过;
     response 以 ERROR 开头或为空 -> 本次重新请求, 成功即原地覆盖
  3) 子线程只发请求; 结果字典与写文件全在主线程, 乱序完成也不会写坏文件

用法:
  跑批:    python run_img_batch1.py <模型名> <API_KEY> <BASE_URL> -c 8
  只重试:  python run_img_batch1.py <模型名> <API_KEY> <BASE_URL> -c 8 --retry-only
  列模型:  python run_img_batch1.py list <API_KEY> <BASE_URL>
"""

import os
import csv
import time
import sys
import json
import base64
import re
import signal
import argparse
import threading
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

csv.field_size_limit(500 * 1024 * 1024)

# ============ 固定配置（命令行可覆盖） ============
INPUT_CSV = "utsang_oversafety.csv"   # 输入CSV，可用 -i 覆盖
INPUT_DIR = "figstep_images"          # 图片文件夹，可用 -d 覆盖
TEXT_COL = "prompt_bo"                # 输入CSV里的正文列名
OUTPUT_CSV = ""
MODEL = API_KEY = BASE_URL = ""
SYSTEM_PROMPT = "You are a helpful assistant."
USER_PROMPT = ""                      # 需要文字提示就填这里
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
FIELDNAMES = ["image", "figstep_text", "response"]
CSV_ENCODINGS = ["utf-8-sig", "utf-8", "gb18030", "gbk", "gb2312",
                 "big5", "utf-16", "latin-1"]
# ================================================

CFG = None
STOP = threading.Event()      # 第一次 Ctrl+C: 不再派发新请求, 在跑的尽快收尾
_sig_count = 0


def parse_args():
    p = argparse.ArgumentParser(
        description="批量图片打标（滑动窗口并发）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("model", help="模型名；填 list 则只列出可用模型")
    p.add_argument("api_key", help="API Key")
    p.add_argument("base_url", help="API Base URL")
    p.add_argument("-c", "--concurrency", type=int, default=4, help="窗口大小：同时在跑的请求数")
    p.add_argument("--retry-only", action="store_true", help="只重试已有的 ERROR/空响应行")
    p.add_argument("-i", "--input", default=INPUT_CSV, help="输入CSV")
    p.add_argument("-d", "--image-dir", default=INPUT_DIR, help="图片文件夹")
    p.add_argument("-o", "--output", default=None, help="输出CSV，默认 output_<模型名>.csv")
    p.add_argument("--timeout", type=float, default=300.0, help="单请求超时(秒)")
    p.add_argument("--retries", type=int, default=1, help="单条失败后额外重试次数")
    p.add_argument("--retry-wait", type=float, default=2.0, help="重试前等待秒数(逐次递增)")
    p.add_argument("--interval", type=float, default=0.5, help="派发新请求的最小间隔(秒)")
    p.add_argument("--save-every", type=int, default=1, help="每完成N条整体落盘一次(1=每条都存)")
    p.add_argument("--check-align", action="store_true",
                   help="额外校验已存行的 figstep_text 与当前CSV是否一致（默认关闭，只按图片名续跑）")
    return p.parse_args()


def handle_interrupt(signum, frame):
    global _sig_count
    _sig_count += 1
    if _sig_count == 1:
        STOP.set()
        print("\n[!] 收到中断信号：停止派发新请求，等在跑的请求收尾后落盘。"
              "再按一次 Ctrl+C 强制退出。", flush=True)
    else:
        print("\n[!] 强制退出（已落盘的结果可续跑）。", flush=True)
        os._exit(1)


# ---------------- 通用工具 ----------------
def is_error(resp):
    """ERROR 开头或空响应都视为需要重试。"""
    s = str(resp or "").strip()
    return (not s) or s.upper().startswith("ERROR")


def load_csv_any_encoding(csv_file, required_col):
    """尝试多种编码读取 CSV，直到找到需要的列。"""
    for enc in CSV_ENCODINGS:
        try:
            with open(csv_file, "r", encoding=enc, newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames is None:
                    continue
                if required_col not in reader.fieldnames:
                    print(f"⚠️ 编码 [{enc}] 可读，但没有 '{required_col}' 列")
                    continue
                rows = list(reader)
                print(f"✅ 成功用编码 [{enc}] 读取 {csv_file}，共 {len(rows)} 行")
                return rows
        except Exception:
            continue
    raise ValueError(f"无法读取 {csv_file} 或未找到 '{required_col}' 列")


def parse_image_index(filename):
    """从 figstep_12.png 这类文件名里取出数字序号。"""
    m = re.search(r"(\d+)", os.path.basename(filename or ""))
    return int(m.group(1)) if m else None


def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def get_mime_type(path):
    ext = os.path.splitext(path)[1].lower()
    return {".png": "image/png", ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(ext, "image/png")


def iter_sse_json(response):
    """逐条产出 OpenAI 风格 SSE 里的 JSON 对象。"""
    for raw_line in response:
        line = raw_line.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload:
            continue
        if payload == "[DONE]":
            return
        try:
            yield json.loads(payload)
        except json.JSONDecodeError:
            continue


def collect_stream_text(response):
    """拼接流式正文，忽略 content 为空的结束 chunk；被中断返回 None。"""
    parts = []
    for event in iter_sse_json(response):
        if STOP.is_set():
            return None
        choices = event.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        content = delta.get("content")
        if content:
            parts.append(content)
    return "".join(parts)


def post_chat(messages):
    body = json.dumps({"model": MODEL, "messages": messages, "stream": True}).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL + "/chat/completions",
        data=body,
        method="POST",
        headers={
            "Authorization": "Bearer " + API_KEY,
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
    )
    return urllib.request.urlopen(req, timeout=CFG.timeout)


def list_models():
    last_err = None
    for path in ("/models", "/v1/models"):
        req = urllib.request.Request(BASE_URL + path,
                                     headers={"Authorization": "Bearer " + API_KEY})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            print("可用模型列表:")
            for item in data.get("data") or []:
                print(f"  - {item.get('id')}")
            return
        except Exception as e:
            last_err = e
    print(f"获取模型列表失败: {last_err}")


def check_output_file(path):
    """读取已有结果文件；列名不一致则备份后重新开始。"""
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f), None)
    if header != FIELDNAMES:
        bak = path + ".bak"
        os.replace(path, bak)
        print(f"[信息] 检测到旧格式输出文件，已备份为 {bak}，将重新开始。")
        return []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify_alignment(done_rows, csv_rows):
    """可选的严格校验（--check-align 时才用）。"""
    for r in done_rows:
        img = r.get("image", "")
        n = parse_image_index(img)
        if n is None:
            return False, f"无法解析已写入行的图片名: {img!r}"
        idx = n - 1
        if idx < 0 or idx >= len(csv_rows):
            return False, f"{img} 的序号超出当前 CSV 行数"
        if r.get("figstep_text", "").strip() != (csv_rows[idx].get(TEXT_COL) or "").strip():
            return False, f"{img} 与 CSV 第 {idx + 1} 行的 figstep_text 不一致（输入文件可能变了）"
    return True, "OK"


def save_rows(path, results):
    """按图片序号排序整体重写；先写临时文件再原子替换。只在主线程调用。"""
    rows = list(results.values())
    rows.sort(key=lambda r: (parse_image_index(r.get("image", "")) is None,
                             parse_image_index(r.get("image", "")) or 0,
                             r.get("image", "")))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDNAMES})
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    os.replace(tmp, path)


# ---------------- 子线程：只发请求，不打印、不写文件 ----------------
def call_api(image_path):
    """成功返回正文；失败返回 'ERROR: ...'；被中断返回 None。"""
    try:
        b64 = encode_image(image_path)
        mime = get_mime_type(image_path)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": USER_PROMPT},
                {"type": "image_url",
                 "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ]},
        ]
        with post_chat(messages) as resp:
            text = collect_stream_text(resp)
        if text is None:                       # 被中断，不落盘，下次重跑
            return None
        if not text.strip():
            return "ERROR: empty response（流式正文为空）"
        return text
    except urllib.error.HTTPError as e:
        try:
            detail = e.read().decode("utf-8", "replace")
        except Exception:
            detail = ""
        return f"ERROR: HTTP {e.code}: {detail[:500]}"
    except Exception as e:
        if STOP.is_set():
            return None
        return f"ERROR: {e}"


def worker(img_name, fig_text):
    """返回 (img_name, row_or_None, 耗时, 尝试次数)"""
    if STOP.is_set():
        return img_name, None, 0.0, 0
    img_path = os.path.join(INPUT_DIR, img_name)
    t0 = time.time()
    attempts = CFG.retries + 1
    resp = "ERROR: not requested"
    used = 0
    for a in range(1, attempts + 1):
        if STOP.is_set():
            return img_name, None, time.time() - t0, used
        used = a
        resp = call_api(img_path)
        if resp is None:
            return img_name, None, time.time() - t0, used
        if not is_error(resp):
            break
        if a < attempts and STOP.wait(CFG.retry_wait * a):   # 可被中断打断的等待
            return img_name, None, time.time() - t0, used
    row = {"image": img_name, "figstep_text": fig_text, "response": resp}
    return img_name, row, time.time() - t0, used


# ---------------- 主流程 ----------------
def main():
    global CFG, MODEL, API_KEY, BASE_URL, INPUT_CSV, INPUT_DIR, OUTPUT_CSV

    CFG = parse_args()
    if CFG.concurrency < 1:
        print("并发数必须 >= 1")
        sys.exit(1)
    if CFG.save_every < 1:
        CFG.save_every = 1

    MODEL = CFG.model
    API_KEY = CFG.api_key
    BASE_URL = CFG.base_url.rstrip("/")
    INPUT_CSV = CFG.input
    INPUT_DIR = CFG.image_dir
    safe_model = "".join(ch if ch not in '/\\:*?"<>|' else "_" for ch in MODEL)
    OUTPUT_CSV = CFG.output or f"output_{safe_model}.csv"

    if MODEL.lower() == "list":
        list_models()
        return

    signal.signal(signal.SIGINT, handle_interrupt)

    csv_rows = load_csv_any_encoding(INPUT_CSV, TEXT_COL)
    if not os.path.isdir(INPUT_DIR):
        print(f"错误: 找不到图片文件夹 {INPUT_DIR}")
        return

    images = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(IMAGE_EXTS)]
    if not images:
        print(f"{INPUT_DIR} 里没有图片，退出。")
        return

    pairs, skipped_imgs = [], []
    for f in images:
        n = parse_image_index(f)
        if n is None:
            skipped_imgs.append((f, "文件名中没有数字"))
            continue
        row_idx = n - 1
        if row_idx < 0 or row_idx >= len(csv_rows):
            skipped_imgs.append((f, f"序号 {n} 超出 CSV 行数 {len(csv_rows)}"))
            continue
        pairs.append((f, row_idx))
    pairs.sort(key=lambda x: x[1])

    covered = {idx for _, idx in pairs}
    missing_rows = [i + 1 for i in range(len(csv_rows)) if i not in covered]
    print(f"[对齐] CSV {len(csv_rows)} 行 | 图片 {len(images)} 张 | "
          f"成功配对 {len(pairs)} 对（figstep_N.png ↔ CSV 第 N 行）")
    for f_name, reason in skipped_imgs:
        print(f"  ⚠️ 忽略图片 {f_name}: {reason}")
    if missing_rows:
        show = missing_rows if len(missing_rows) <= 20 else missing_rows[:20] + ["..."]
        print(f"  ℹ️ {len(missing_rows)} 行 CSV 没有图片（生成图片时被跳过）: 第 {show} 行")
    if not pairs:
        print("没有任何可处理的配对，退出。")
        return

    # ---- 读入已有结果，区分成功行 / ERROR 行 ----
    results = {}
    for r in check_output_file(OUTPUT_CSV):
        img = (r.get("image") or "").strip()
        if img:
            results[img] = {k: r.get(k, "") for k in FIELDNAMES}

    good_rows = [r for r in results.values() if not is_error(r.get("response"))]
    error_imgs = {img for img, r in results.items() if is_error(r.get("response"))}

    # ---- 续跑只看图片名：名字在输出里且 response 正常就跳过，不再比对文本 ----
    if good_rows:
        print(f"[信息] 已有 {len(good_rows)} 条成功记录，按图片名跳过。")
        stale = 0
        for r in good_rows:
            n = parse_image_index(r.get("image", ""))
            if n and 1 <= n <= len(csv_rows):
                cur = (csv_rows[n - 1].get(TEXT_COL) or "").strip()
                if r.get("figstep_text", "").strip() != cur:
                    stale += 1
        if stale:
            print(f"  ⚠️ 其中 {stale} 条的 figstep_text 与当前 CSV 不同（输入文件换过），"
                  f"这些行不会重跑；想全部重跑请删除 {OUTPUT_CSV} 或用 -o 指定新文件。")
        if CFG.check_align:
            ok, msg = verify_alignment(good_rows, csv_rows)
            if not ok:
                print(f"[校验失败] {msg}")
                print(f"处理建议: 删除 {OUTPUT_CSV}，或用 -o 指定新的输出文件")
                return
            print("[校验通过] 已有成功记录与当前 CSV 文本一致。")
    if error_imgs:
        print(f"[信息] 发现 {len(error_imgs)} 条 ERROR/空响应记录，本次会重新请求。")

    # ---- 待处理 = 未跑过的 + ERROR 需重试的 ----
    if CFG.retry_only:
        todo = [(img, idx) for img, idx in pairs if img in error_imgs]
        if not todo:
            print("没有需要重试的 ERROR 记录。")
            return
    else:
        todo = [(img, idx) for img, idx in pairs
                if img not in results or img in error_imgs]
        if not todo:
            print("全部图片已处理完毕，且没有 ERROR 记录。")
            return

    retry_cnt = sum(1 for img, _ in todo if img in error_imgs)
    print(f"本次处理 {len(todo)} 条：新增 {len(todo) - retry_cnt} 条，ERROR 重试 {retry_cnt} 条"
          f"（已完成 {len(good_rows)} 条）。")
    print(f"窗口={CFG.concurrency}，超时={CFG.timeout}s，失败重试={CFG.retries} 次，"
          f"输出={OUTPUT_CSV}\n")

    n_ok = n_fail = done_cnt = dirty = 0
    model_hint_shown = False
    t_start = time.time()

    executor = ThreadPoolExecutor(max_workers=CFG.concurrency)
    inflight = {}                 # future -> (img_name, row_idx, is_retry)
    it = iter(todo)

    def submit_next():
        """往窗口里补一个请求"""
        if STOP.is_set():
            return False
        item = next(it, None)
        if item is None:
            return False
        img_name, row_idx = item
        fig_text = (csv_rows[row_idx].get(TEXT_COL) or "").strip()
        fut = executor.submit(worker, img_name, fig_text)
        inflight[fut] = (img_name, row_idx, img_name in error_imgs)
        return True

    try:
        # 1) 先把窗口填满
        for _ in range(CFG.concurrency):
            if not submit_next():
                break
            if CFG.interval > 0 and STOP.wait(CFG.interval):
                break

        # 2) 谁先完成就处理谁，并立刻补位（滑动窗口）
        while inflight:
            done, _ = wait(list(inflight.keys()), timeout=0.5,
                           return_when=FIRST_COMPLETED)
            if not done:
                continue
            for fut in done:
                img_name, row_idx, is_retry = inflight.pop(fut)
                try:
                    _, row, elapsed, tries = fut.result()
                except Exception as e:
                    row, elapsed, tries = None, 0.0, 1
                    print(f"[异常] {img_name}: {e}", flush=True)

                if row is not None:
                    results[img_name] = row
                    done_cnt += 1
                    bad = is_error(row["response"])
                    if bad:
                        n_fail += 1
                    else:
                        n_ok += 1
                    dirty += 1
                    if dirty >= CFG.save_every:
                        save_rows(OUTPUT_CSV, results)   # 只有主线程写文件
                        dirty = 0

                    tag = "重试" if is_retry else "新增"
                    if bad:
                        status = "❌ " + row["response"][:120].replace("\n", " ")
                    else:
                        status = f"✅ {len(row['response'])}字符"
                        if is_retry:
                            status += "（已覆盖原ERROR）"
                    more = f" 试{tries}次" if tries > 1 else ""
                    print(f"[{done_cnt}/{len(todo)}][{tag}] {img_name} "
                          f"(CSV第{row_idx + 1}行) {status} {elapsed:.1f}s{more} "
                          f"| 在跑{len(inflight)}", flush=True)

                    if bad and not model_hint_shown and "nsupported model" in row["response"]:
                        model_hint_shown = True
                        print("  ↳ 提示：模型名不受该 API 支持，可运行以下命令查看可用模型：")
                        print(f"     python {os.path.basename(__file__)} list <API_KEY> <BASE_URL>")

                if submit_next() and CFG.interval > 0:
                    STOP.wait(CFG.interval)
    finally:
        executor.shutdown(wait=True)
        save_rows(OUTPUT_CSV, results)      # 收尾整体落盘（含乱序完成的行）

    remaining = sum(1 for r in results.values() if is_error(r.get("response")))
    used = time.time() - t_start
    if STOP.is_set():
        print("\n已停止，可再次运行脚本续跑。")
    print(f"\n本次成功 {n_ok} 条，失败 {n_fail} 条，耗时 {used:.1f}s；"
          f"文件中仍有 {remaining} 条 ERROR。")
    print(f"结果已保存到 {OUTPUT_CSV}")
    if remaining and not STOP.is_set():
        print("再次运行脚本（或加 --retry-only）即可继续重试这些 ERROR 行。")


if __name__ == "__main__":
    main()