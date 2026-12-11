"""A tiny random mistral3 (ministral3 text tower, as Devstral Small 2) with Devstral's own tokenizer files, for a CPU
SFT dry run. Uses Halo's test helper; then copies the upstream tokenizer/template/generation config over it.

    cd /workspace && python build_tiny.py <devstral files dir> <out dir>
"""

import shutil
import sys

from transformers import AutoTokenizer

from tests.common.tiny_models import TINY_MINISTRAL3_VLM_FAMILY, build_tiny_family_checkpoint

src, dst = sys.argv[1], sys.argv[2]
shutil.rmtree(dst, ignore_errors=True)
build_tiny_family_checkpoint(TINY_MINISTRAL3_VLM_FAMILY, dst, tokenizer=AutoTokenizer.from_pretrained(src))
for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
    shutil.copy(f"{src}/{f}", f"{dst}/{f}")
print("tiny checkpoint at", dst)
