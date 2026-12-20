"""Reuse the checked two-gradient inputs and replace the launch loop."""
from pathlib import Path
import sys

src=Path("../02.26-ppu-backward/scripts/backward.cuh").read_text()
header=src[:src.index("template<class Schedule>")].replace("#pragma once","")
body=src[src.index("    int t=s.t,"):src.index("    Stream producer,consumer;")]
assert "for (auto &v:hx)" in body
body=body.replace("for (auto &v:hx) v=__float2bfloat16((gen()%2)?1.f:-1.f);",
                  "for (auto &v:hx) v=__float2bfloat16((gen()%2)?1.f:0.f);")
assert "1.f:0.f" in body
code=Path("scripts/consumer.cuh").read_text()
Path(sys.argv[1]).write_text(header+code.replace("// INSERT_FIXTURE",body))
