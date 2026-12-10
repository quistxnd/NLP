FROM vllm/vllm-openai:v0.35.0

# Build against the PyTorch and CUDA shipped with this vLLM image.
ARG GGUF_PLUGIN_REV=497542d12327a67f806345438238ea702cadd824
RUN apt-get update && apt-get install -y --no-install-recommends g++ git && \
    rm -rf /var/lib/apt/lists/* && \
    uv pip install --system 'setuptools>=77.0.3,<81' wheel ninja && \
    TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=2 uv pip install --system --no-build-isolation \
    "vllm-gguf-plugin @ git+https://github.com/vllm-project/vllm-gguf-plugin.git@${GGUF_PLUGIN_REV}"

# Use the Transformers config classes and vLLM's text-only model for this GGUF.
RUN sed -i \
    -e 's/from vllm.transformers_utils.configs.qwen3_5 import Qwen3_5Config/from transformers import Qwen3_5Config/' \
    -e 's/from vllm.transformers_utils.configs.qwen3_5_moe import Qwen3_5MoeConfig/from transformers import Qwen3_5MoeConfig/' \
    -e 's/"qwen3_5_text": "Qwen3_5ForConditionalGeneration"/"qwen3_5_text": "Qwen3_5ForCausalLM"/' \
    /usr/local/lib/python3.14/dist-packages/vllm_gguf_plugin/weights_adapter/qwen3_5.py

RUN python3 - <<'PY'
import json
from pathlib import Path
from huggingface_hub import hf_hub_download

original = Path(hf_hub_download("Qwen/Qwen3.5-9B", "config.json"))
text_config = json.loads(original.read_text())["text_config"]
text_config["model_type"] = "qwen3_5_text"
text_config["architectures"] = ["Qwen3_5ForCausalLM"]
destination = Path("/opt/lab6/qwen-text/config.json")
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(json.dumps(text_config), encoding="utf-8")
PY
