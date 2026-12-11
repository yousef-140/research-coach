import faiss
import numpy as np
import os
from pathlib import Path


FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "faiss_index.bin")


class FaissIndex:
    def __init__(self, dimension: int, path: str | None = None):
        self.dimension = dimension
        self.path = str(Path(path or FAISS_INDEX_PATH))
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.index = faiss.IndexFlatIP(dimension)
        if os.path.exists(self.path):
            self.index = faiss.read_index(self.path)

    def add(self , vectors:np.ndarray):
        self.index.add(vectors)
        self.save()


    def save(self):
        faiss.write_index(self.index ,self.path)

    def remove_positions(self, positions):
        if not positions:
            return
        ids = np.asarray(positions, dtype=np.int64)
        self.index.remove_ids(ids)
        self.save()
        

    def search(self , query_vector:np.ndarray, top_k:int):
        distances, indices = self.index.search(query_vector, top_k)
        return distances, indices