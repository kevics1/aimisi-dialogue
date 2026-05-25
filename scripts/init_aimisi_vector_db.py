"""初始化爱弥斯向量数据库（多 Collection 架构）。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.database.collections import MultiCollectionStore
from src.paths import VECTOR_DB_DIR
from scripts.import_aimisi_data import extract_aimisi_memories


def main() -> None:
    store = MultiCollectionStore(persist_directory=VECTOR_DB_DIR)
    store.reset()

    memories = extract_aimisi_memories()
    count = store.add_memories(memories)
    print(f"已导入 {count} 条记忆到多 Collection 向量数据库")


if __name__ == "__main__":
    main()
