import os
from huggingface_hub import snapshot_download

# 配置镜像源+超时（300秒=5分钟）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "300"

# 自动断点续传下载
snapshot_download(
    repo_id="FunAudioLLM/Fun-Audio-Chat-8B",
    local_dir="./Fun-Audio-Chat-8B",
    local_dir_use_symlinks=False,
    max_workers=1,  # 单线程（最稳定）
)
snapshot_download(
    repo_id="FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
    local_dir="./Fun-CosyVoice3-0.5B-2512",
    local_dir_use_symlinks=False,
    max_workers=1,  # 单线程（最稳定）
)
print("✅ 下载/续传完成！")