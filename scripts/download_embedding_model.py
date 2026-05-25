"""下载嵌入模型到项目本地目录，避免每次启动时联网下载。

用法：
    python scripts/download_embedding_model.py                # 直接下载
    python scripts/download_embedding_model.py --mirror       # 使用 hf-mirror.com 镜像
    python scripts/download_embedding_model.py --mirror https://your-mirror.com  # 自定义镜像
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.paths import EMBEDDING_MODEL_DIR

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
DEFAULT_MIRROR = "https://hf-mirror.com"


def main() -> None:
    parser = argparse.ArgumentParser(description="下载嵌入模型到本地目录")
    parser.add_argument(
        "--mirror",
        nargs="?",
        const=DEFAULT_MIRROR,
        default=None,
        help=f"使用 HuggingFace 镜像（默认: {DEFAULT_MIRROR}）",
    )
    args = parser.parse_args()

    if args.mirror is not None:
        os.environ["HF_ENDPOINT"] = args.mirror
        print(f"使用镜像: {args.mirror}")

    if EMBEDDING_MODEL_DIR.exists() and any(EMBEDDING_MODEL_DIR.iterdir()):
        print(f"模型已存在于 {EMBEDDING_MODEL_DIR}，跳过下载")
        return

    EMBEDDING_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import snapshot_download
        print(f"正在下载 {MODEL_NAME} 到 {EMBEDDING_MODEL_DIR} ...")
        snapshot_download(
            repo_id=MODEL_NAME,
            local_dir=str(EMBEDDING_MODEL_DIR),
        )
    except ImportError:
        print("huggingface_hub 未安装，使用 SentenceTransformer 下载 ...")
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(MODEL_NAME)
        model.save(str(EMBEDDING_MODEL_DIR))
    except Exception as exc:
        print(f"下载失败: {exc}")
        print(f"提示: 尝试使用镜像: python scripts/download_embedding_model.py --mirror")
        sys.exit(1)

    size_mb = sum(f.stat().st_size for f in EMBEDDING_MODEL_DIR.rglob("*") if f.is_file()) / 1024 / 1024
    print(f"模型已保存到 {EMBEDDING_MODEL_DIR}（{size_mb:.1f} MB）")


if __name__ == "__main__":
    main()