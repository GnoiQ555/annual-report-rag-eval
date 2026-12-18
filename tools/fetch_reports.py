"""从巨潮资讯（cninfo）批量下载 A 股年度报告 PDF 到 data/raw/。

用法:
    python tools/fetch_reports.py            # 下载缺的文件
    python tools/fetch_reports.py --force    # 全部重下

设计说明:
- 一次搜一家公司的「年度报告」公告，按年份挑出干净的那份（排除摘要 / 英文版 / 更正版）。
- 已存在的文件默认跳过，所以中断后重跑即可补全。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

API = "http://www.cninfo.com.cn/new"
STATIC = "http://static.cninfo.com.cn/"
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

# (代码, 简称, 行业) —— 行业分散，方便造跨文档综合题
COMPANIES = [
    ("600519", "贵州茅台", "白酒"),
    ("000333", "美的集团", "家电"),
    ("002594", "比亚迪", "汽车"),
    ("300750", "宁德时代", "锂电池"),
    ("601318", "中国平安", "保险"),
    ("600036", "招商银行", "银行"),
    ("002415", "海康威视", "安防电子"),
    ("601899", "紫金矿业", "有色金属"),
    ("600887", "伊利股份", "乳制品"),
    ("600276", "恒瑞医药", "医药"),
]

YEARS = [2021, 2022, 2023, 2024, 2025]

# 标题里出现这些词的一律不要（摘要、英文版、更正/修订、取消、问询、半年报等）
BAD_TITLE = re.compile(
    r"摘要|摘|英文|取消|终止|问询|反馈|意见|说明|公告|更正|修订|已取消|半年|季度"
)

# 年报标题有四种常见写法：2022年年度报告 / 2022年度报告 / 2024年报 / 2024年年报报告
TITLE_PATTERNS = (
    r"{y}\s*年\s*年度报告",
    r"{y}\s*年度报告",
    r"{y}\s*年?\s*年报",
)


def _request(url: str, data: dict | None = None) -> bytes:
    body = urllib.parse.urlencode(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, headers={
        "User-Agent": UA,
        "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
        "Referer": "http://www.cninfo.com.cn/new/commonUrl?url=disclosure/list/notice",
        "Accept": "*/*",
    })
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def get_orgid(code: str) -> str:
    raw = _request(f"{API}/information/topSearch/query", {"keyWord": code, "maxNum": 10})
    items = json.loads(raw.decode("utf-8"))
    for it in items:
        if it.get("code") == code:
            return it["orgId"]
    raise RuntimeError(f"找不到 {code} 的 orgId")


def list_annual_reports(code: str, orgid: str, se_date: str = "") -> list[dict]:
    """拉这家公司「年度报告」类公告。se_date 形如 2022-01-01~2022-12-31。

    按公告年份收窄范围，避免公告太多的公司（如银行）翻不到年报那一页。
    """
    out: list[dict] = []
    for page in range(1, 4):
        raw = _request(f"{API}/hisAnnouncement/query", {
            "pageNum": page,
            "pageSize": 30,
            "column": "szse",
            "tabName": "fulltext",
            "plate": "",
            "stock": f"{code},{orgid}",
            "searchkey": "",
            "secid": "",
            "category": "category_ndbg_szsh",
            "trade": "",
            "seDate": se_date,
            "sortName": "",
            "sortType": "",
            "isHLtitle": "true",
        })
        payload = json.loads(raw.decode("utf-8"))
        anns = payload.get("announcements") or []
        out.extend(anns)
        if not payload.get("hasMore") or not anns:
            break
        time.sleep(0.5)
    return out


def pick_for_year(anns: list[dict], year: int) -> dict | None:
    pats = [re.compile(p.format(y=year)) for p in TITLE_PATTERNS]
    cands = [
        a for a in anns
        if any(p.search(a["announcementTitle"]) for p in pats)
        and not BAD_TITLE.search(a["announcementTitle"])
    ]
    if not cands:
        return None
    cands.sort(key=lambda a: a["announcementTime"], reverse=True)
    return cands[0]


def download(url: str, dest: Path) -> int:
    data = _request(url)
    dest.write_bytes(data)
    return len(data)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="已存在的文件也重下")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    ok, skip, fail = 0, 0, []
    for code, name, _industry in COMPANIES:
        try:
            orgid = get_orgid(code)
        except Exception as exc:  # noqa: BLE001
            print(f"[ERR ] {code} {name} 取 orgId 失败: {exc}", flush=True)
            fail.append(f"{code} orgid")
            continue

        for year in YEARS:
            dest = RAW / f"{code}_{name}_{year}年度报告.pdf"
            if dest.exists() and dest.stat().st_size > 50_000 and not args.force:
                skip += 1
                continue
            try:
                anns = list_annual_reports(code, orgid, f"{year + 1}-01-01~{year + 1}-12-31")
            except Exception as exc:  # noqa: BLE001
                print(f"[ERR ] {code} {name} {year} 取公告列表失败: {exc}", flush=True)
                fail.append(f"{code} {year}")
                continue
            ann = pick_for_year(anns, year)
            if ann is None:
                print(f"[MISS] {code} {name} {year} 无匹配公告", flush=True)
                fail.append(f"{code} {year}")
                continue
            url = STATIC + ann["adjunctUrl"]
            try:
                size = download(url, dest)
                ok += 1
                print(f"[OK  ] {dest.name}  {size/1024/1024:.1f}MB  {ann['announcementTitle']}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[ERR ] {dest.name} 下载失败: {exc}", flush=True)
                fail.append(f"{code} {year}")
            time.sleep(1.0)

    print(f"\n完成: 新下载 {ok} / 跳过 {skip} / 失败 {len(fail)}", flush=True)
    if fail:
        print("失败项: " + ", ".join(fail), flush=True)
    return 0 if not fail else 1


if __name__ == "__main__":
    sys.exit(main())
