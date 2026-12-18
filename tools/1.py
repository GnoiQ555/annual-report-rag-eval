

import pymupdf
doc = pymupdf.open(r"data\raw\600519_贵州茅台_2021年度报告.pdf")
for i, page in enumerate(doc, 1):
    print(f"--- 第 {i} 页 ---")
    print(page.get_text("text"))







