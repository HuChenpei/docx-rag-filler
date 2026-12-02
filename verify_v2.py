# -*- coding: utf-8 -*-
"""验证 v2：失败红卡 + on_generate_click 输出结构（5个输出含 download_file）"""
import io
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from gradio_client import Client

client = Client("http://127.0.0.1:7860")
out = Path("verify_v2_output.txt")
buf = []

# 1) API 结构
d = client.view_api(return_format="dict")
buf.append("=== named_endpoints ===")
for ep in d["named_endpoints"]:
    buf.append(str(ep))
buf.append("=== unnamed_endpoints ===")
for ep in d["unnamed_endpoints"]:
    buf.append(str(ep))

# 2) 失败场景：不上传模板
buf.append("")
buf.append("=== FAIL SCENARIO (no template) ===")
result = client.predict(
    template_file=None,
    main_resource=None,
    spec_file=None,
    secondary_resource=None,
    temperature=0.3,
    extra_requirements="",
    api_name="/on_generate_click",
)
buf.append("result type: " + str(type(result)))
if isinstance(result, (tuple, list)):
    buf.append("num outputs: " + str(len(result)))
    for i, item in enumerate(result):
        buf.append(f"[{i}] = {item}")
else:
    buf.append(str(result))

with out.open("w", encoding="utf-8") as f:
    f.write("\n".join(buf))
print("WRITTEN")