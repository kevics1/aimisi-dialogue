"""快速检索测试（多 Collection 架构）。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.database.collections import MultiCollectionStore
from src.paths import VECTOR_DB_DIR


def main() -> None:
    store = MultiCollectionStore(persist_directory=VECTOR_DB_DIR)

    queries = [
        "爱弥斯的性格特点",
        "战斗中的语音",
        "关于莫宁",
        "爱弥斯有什么烦恼？",
    ]

    for q in queries:
        results = store.hybrid_retrieve(q, top_k=3)
        print(f"\n查询: {q}")
        for r in results:
            mt = r["metadata"].get("memory_type", "")
            vc = r["metadata"].get("voice_category", "")
            print(f"  [{mt}|{vc}] score={r['score']:.4f} {r['text'][:60]}")


if __name__ == "__main__":
    main()
