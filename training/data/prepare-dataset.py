from huggingface_hub import snapshot_download

# 替换为你的数据集名称，比如 "lmsys/lmsys-chat-1m"
repo_id = "GSQA/spoken-alpaca-gpt4"  

# 下载整个数据集仓库到指定路径（比如 ./hf_dataset 文件夹）

local_dir = snapshot_download(
    repo_id=repo_id,
    repo_type="dataset",  # 固定为 "dataset"
    local_dir="./spoken-alpaca-gpt4",  # 本地保存路径
    local_dir_use_symlinks=False  # 禁用软链接，避免跨设备问题
)

print(f"数据集已下载到：{local_dir}")