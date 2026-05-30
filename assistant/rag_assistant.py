"""
DriveVLM-mini AI Assistant — RAG-powered Q&A over the codebase.

Like Grok, but for your own project:
  - Indexes all Python source files + README + papers
  - Answers questions about architecture, training, deployment
  - Uses FAISS for vector retrieval + local LLM (or API) for generation
  - Knows about the live training run (reads checkpoint stats)

Examples:
    assistant> What is the voxel pooling bottleneck and how did we fix it?
    assistant> How does the LSS camera projection work?
    assistant> What is the current training loss?
    assistant> Explain the terrain relative navigation module
    assistant> How do I run the TensorRT export?

Usage:
    # Interactive chat
    python assistant/rag_assistant.py

    # Single query
    python assistant/rag_assistant.py --query "How does occupancy prediction work?"

    # Re-index (after adding new files)
    python assistant/rag_assistant.py --reindex
"""

import sys
import os
import argparse
import json
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

# ── Paper summaries (hardcoded knowledge base — key papers for this stack) ───

PAPER_SUMMARIES = [
    {
        "id": "lss",
        "title": "Lift, Splat, Shoot (Philion & Fidler, NeurIPS 2020)",
        "content": """
        Lift-Splat-Shoot (LSS) is the core camera-only BEV algorithm used in this project.
        Key ideas:
        1. LIFT: Each camera pixel predicts a depth distribution over D depth bins.
           The pixel features are "lifted" to 3D by weighting along each depth bin.
           Output: (D, H, W, C) frustum of features per camera.
        2. SPLAT: All 6 camera frustums are projected into a shared ego-vehicle BEV grid
           using the known camera calibration (intrinsics + extrinsics).
           Implemented via scatter_add_ (Python) or our custom CUDA voxel_pool kernel.
           Output: (B, C, Y, X) BEV feature map.
        3. SHOOT: Future work in the paper — trajectory planning. We implement this
           with our TrajectoryPlanner MLP.
        File: models/lss.py — LiftSplat class, DepthNet, voxel_pooling()
        The main bottleneck is voxel_pooling — replaced by csrc/voxel_pool.cu (~9x speedup).
        """,
    },
    {
        "id": "centerpoint",
        "title": "CenterPoint (Yin et al., CVPR 2021)",
        "content": """
        CenterPoint is the 3D object detection head used in this project.
        Key ideas:
        - Represents objects as center points on a BEV heatmap (not anchors).
        - Uses Gaussian heatmap encoding: GT boxes -> Gaussian blobs at box centers.
        - Focal loss (from CornerNet) for heatmap regression — handles class imbalance.
        - Regression heads predict: offset (dx, dy), height (z), size (w, l, h), rotation (sin, cos).
        - Decoding: top-k NMS on heatmap peaks + decode regression outputs.
        Files: models/head.py — CenterPointHead, focal_loss, decode_detections()
               data/nuscenes_dataset.py — _encode_gt() for Gaussian targets
        Works on the 128×128 BEV grid produced by LSS + BEVEncoder.
        """,
    },
    {
        "id": "sort",
        "title": "SORT (Bewley et al., 2016) — multi-object tracking",
        "content": """
        SORT (Simple Online and Realtime Tracking) is the tracker used for BEV multi-object tracking.
        Key ideas:
        - Each detected object has a Kalman filter tracking state: [x, y, vx, vy, log_w, log_l, yaw]
        - Prediction: KF predicts next state using constant-velocity model.
        - Association: Hungarian algorithm on cost matrix (center-distance in BEV).
        - Class gating: boxes only matched within same class.
        - Track management: min_hits to confirm, max_age to delete.
        File: models/tracker.py — BEVTracker, KalmanBoxTracker
        We use filterpy.kalman.KalmanFilter and scipy.optimize.linear_sum_assignment.
        """,
    },
    {
        "id": "occupancy",
        "title": "Tesla Occupancy Networks (AI Day 2022)",
        "content": """
        Tesla's occupancy networks (presented at AI Day 2022) predict 3D semantic voxels from cameras.
        Key ideas:
        - 3D voxel grid output instead of 2D BEV — captures vertical structure.
        - 12 semantic classes: free space, car, truck, bus, pedestrian, cyclist, barrier, cone, etc.
        - Occupancy flow: per-voxel velocity (vx, vy) for dynamic objects.
        - Lovász-Softmax loss: directly optimises mean IoU (better than cross-entropy for imbalanced voxels).
        Files: models/occ_head.py — OccupancyHead, ZLifter, OccDecoder3D, OccFlowHead
               data/occ_gt.py — GT voxel rasterization from nuScenes 3D boxes
               demo/vis_occ.py — occupancy visualization
        Our implementation: 16 Z-slices × 128×128 BEV = 262,144 voxels per frame.
        """,
    },
    {
        "id": "qwen2vl",
        "title": "Qwen2-VL (Wang et al., 2024)",
        "content": """
        Qwen2-VL-2B is the vision-language model used in DriveVLM-mini.
        Key ideas:
        - Multimodal model accepting multiple images + text.
        - 2B parameter version runs in ~2GB VRAM with 4-bit quantization (NF4).
        - Supports multi-image input: we feed all 6 camera images.
        - Fine-tuned with LoRA (rank=16) on our driving QA dataset.
        Files: models/vlm_interface.py — DriveVLMInterface, 4-bit loading
               models/language_conditioner.py — cross-attention BEV conditioning
               data/driving_qa.py — DrivingQADataset (646 QA pairs from nuScenes)
               train_drivevlm.py — LoRA fine-tuning script
        Interview point: VLM + perception fusion is the frontier; Wayve, Waymo, and Tesla
        are all moving in this direction.
        """,
    },
    {
        "id": "trn",
        "title": "Terrain Relative Navigation (SpaceX / NASA)",
        "content": """
        Terrain Relative Navigation (TRN) is a visual positioning technique used for precise landing.
        Used in: Falcon 9 booster recovery, Starship landing, Mars Perseverance rover, NASA ALHAT.
        Key ideas:
        - Downward camera captures terrain during descent.
        - Pre-stored overhead map of landing site loaded before launch.
        - Cross-correlation between current camera features and map features gives position fix.
        - Fused with IMU + GPS for precise touchdown point estimation.
        - Also detects landing hazards (rocks, slopes, craters) for site avoidance.
        File: models/terrain_nav.py — TerrainRelativeNav, normalized_cross_correlation, LandingHazardHead
        Our module adapts LSS-style feature extraction to a single downward camera + known terrain map.
        """,
    },
]


# ── Code indexer ──────────────────────────────────────────────────────────────

def index_codebase(root: Path) -> list:
    """
    Walk Python source files and produce text chunks for embedding.
    Each chunk = one function or class docstring + signature.
    """
    chunks = []
    exclude_dirs = {"__pycache__", ".git", "data/nuscenes", "outputs", "assets"}

    for py_file in root.rglob("*.py"):
        # Skip excluded dirs and test/check scripts
        if any(ex in py_file.parts for ex in exclude_dirs):
            continue

        try:
            text = py_file.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        rel = py_file.relative_to(root)

        # Split into ~800-char chunks (rough paragraph splitting)
        lines  = text.split("\n")
        chunk  = []
        for line in lines:
            chunk.append(line)
            if len("\n".join(chunk)) > 800 and (
                line.startswith("def ") or line.startswith("class ") or line == ""
            ):
                chunks.append({
                    "id":      str(rel),
                    "file":    str(rel),
                    "content": "\n".join(chunk),
                })
                chunk = []

        if chunk:
            chunks.append({"id": str(rel) + "_tail", "file": str(rel),
                            "content": "\n".join(chunk)})

    return chunks


def index_readme(root: Path) -> list:
    readme = root / "README.md"
    if not readme.exists():
        return []
    text = readme.read_text(encoding="utf-8", errors="ignore")
    # Split by ## sections
    sections = text.split("\n## ")
    return [{"id": f"readme_{i}", "file": "README.md", "content": s[:1200]}
            for i, s in enumerate(sections)]


def get_training_status(root: Path) -> str:
    """Live training status from checkpoint."""
    best = root / "outputs" / "bev_mini" / "best.pth"
    last = root / "outputs" / "bev_mini" / "last.pth"

    lines = []
    for name, path in [("best", best), ("last", last)]:
        if path.exists():
            import torch
            try:
                ckpt = torch.load(path, map_location="cpu", weights_only=True)
                epoch    = ckpt.get("epoch", "?")
                val_loss = ckpt.get("val_loss", "?")
                mtime    = time.ctime(path.stat().st_mtime)
                lines.append(f"{name}.pth: epoch={epoch}, val_loss={val_loss:.4f if isinstance(val_loss, float) else val_loss}, updated={mtime}")
            except Exception as e:
                lines.append(f"{name}.pth: could not read ({e})")
    return "\n".join(lines) if lines else "No checkpoints found."


# ── Embedding (sentence-transformers or TF-IDF fallback) ─────────────────────

class Embedder:
    def __init__(self):
        self._model  = None
        self._use_st = False
        self._tfidf  = None

    def load(self):
        try:
            from sentence_transformers import SentenceTransformer
            self._model  = SentenceTransformer("all-MiniLM-L6-v2")
            self._use_st = True
            print("[RAG] Using sentence-transformers (semantic search)")
        except ImportError:
            print("[RAG] sentence-transformers not found — using TF-IDF keyword search")
            print("      Install for better results: pip install sentence-transformers")

    def embed(self, texts: list) -> np.ndarray:
        if self._use_st:
            return self._model.encode(texts, show_progress_bar=False,
                                       convert_to_numpy=True)
        return self._tfidf_embed(texts)

    def fit_tfidf(self, corpus: list):
        """Fit TF-IDF on the full corpus. Must be called before embed() on queries."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._tfidf = TfidfVectorizer(max_features=4096, stop_words="english")
        self._tfidf.fit(corpus)

    def _tfidf_embed(self, texts: list) -> np.ndarray:
        from sklearn.feature_extraction.text import TfidfVectorizer
        if self._tfidf is None:
            # First call: fit on the provided texts (build_index path)
            self._tfidf = TfidfVectorizer(max_features=4096, stop_words="english")
            self._tfidf.fit(texts)
        return self._tfidf.transform(texts).toarray().astype(np.float32)


# ── FAISS index ────────────────────────────────────────────────────────────────

class FAISSIndex:
    def __init__(self, dim: int, use_faiss: bool = True):
        self.use_faiss = use_faiss
        self.embeddings = None
        self.dim = dim

        if use_faiss:
            try:
                import faiss
                self.index = faiss.IndexFlatIP(dim)  # Inner product (cosine after norm)
            except ImportError:
                self.use_faiss = False

    def add(self, embeddings: np.ndarray):
        if self.use_faiss:
            import faiss
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)
            self.index.add((embeddings / norms).astype(np.float32))
        else:
            self.embeddings = embeddings

    def search(self, query_emb: np.ndarray, k: int = 5):
        if self.use_faiss:
            import faiss
            norm = np.linalg.norm(query_emb)
            q    = (query_emb / (norm + 1e-8)).reshape(1, -1).astype(np.float32)
            _, indices = self.index.search(q, k)
            return indices[0].tolist()
        else:
            # Cosine similarity fallback
            norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
            normed = self.embeddings / np.where(norms == 0, 1, norms)
            qn = query_emb / (np.linalg.norm(query_emb) + 1e-8)
            scores = normed @ qn
            return np.argsort(-scores)[:k].tolist()


# ── RAG Assistant ─────────────────────────────────────────────────────────────

class DriveAssistant:
    """
    RAG-powered AI assistant for the DriveVLM-mini project.

    Knowledge sources:
    1. All Python source files (chunked by function/class)
    2. README.md sections
    3. Hardcoded paper summaries (LSS, CenterPoint, SORT, Occupancy, Qwen2-VL, TRN)
    4. Live training status (reads checkpoint files)

    Generation: local LLM via ollama (llama3/mistral) or simple context display
    """

    def __init__(self, root: Path, index_path: Path = None):
        self.root       = root
        self.index_path = index_path or (root / "outputs" / "rag_index.json")
        self.embedder   = Embedder()
        self.chunks     = []
        self.faiss_idx  = None
        self._llm       = None

    def build_index(self):
        print("Building RAG index...")
        self.embedder.load()

        # Collect all chunks
        code_chunks   = index_codebase(self.root)
        readme_chunks = index_readme(self.root)
        paper_chunks  = [{"id": p["id"], "file": "papers",
                           "content": p["title"] + "\n" + p["content"]}
                         for p in PAPER_SUMMARIES]

        self.chunks = code_chunks + readme_chunks + paper_chunks
        print(f"  Code chunks:   {len(code_chunks)}")
        print(f"  README chunks: {len(readme_chunks)}")
        print(f"  Paper summaries: {len(paper_chunks)}")
        print(f"  Total: {len(self.chunks)}")

        # Embed
        texts = [c["content"] for c in self.chunks]
        embeds = self.embedder.embed(texts)

        # FAISS index
        dim = embeds.shape[1]
        self.faiss_idx = FAISSIndex(dim)
        self.faiss_idx.add(embeds)

        # Save index metadata
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.index_path, "w") as f:
            json.dump([{"id": c["id"], "file": c["file"],
                        "content": c["content"][:300]}
                       for c in self.chunks], f, indent=2)

        # Save embeddings
        np.save(str(self.index_path).replace(".json", "_emb.npy"), embeds)
        print(f"Index saved: {self.index_path}")

    def load_index(self):
        if not self.index_path.exists():
            self.build_index()
            return

        print("Loading existing RAG index...")
        self.embedder.load()

        with open(self.index_path) as f:
            meta = json.load(f)

        emb_path = str(self.index_path).replace(".json", "_emb.npy")
        embeds   = np.load(emb_path)

        # Reload full chunks from source (meta only has previews)
        code_chunks   = index_codebase(self.root)
        readme_chunks = index_readme(self.root)
        paper_chunks  = [{"id": p["id"], "file": "papers",
                           "content": p["title"] + "\n" + p["content"]}
                         for p in PAPER_SUMMARIES]
        self.chunks = code_chunks + readme_chunks + paper_chunks

        # Refit TF-IDF on the corpus so query embeddings use the same vocabulary
        if not self.embedder._use_st:
            corpus = [c["content"] for c in self.chunks]
            self.embedder.fit_tfidf(corpus)

        dim = embeds.shape[1]
        self.faiss_idx = FAISSIndex(dim)
        self.faiss_idx.add(embeds)
        print(f"Index loaded: {len(self.chunks)} chunks")

    def retrieve(self, query: str, k: int = 5) -> list:
        q_emb    = self.embedder.embed([query])[0]
        indices  = self.faiss_idx.search(q_emb, k)
        return [self.chunks[i] for i in indices if i < len(self.chunks)]

    def _try_load_llm(self):
        """Try to load a local LLM via ollama for generation."""
        if self._llm is not None:
            return self._llm

        try:
            import subprocess
            result = subprocess.run(["ollama", "list"], capture_output=True, text=True)
            if result.returncode == 0:
                models = result.stdout
                for preferred in ["llama3", "mistral", "qwen2", "phi3"]:
                    if preferred in models:
                        self._llm = preferred
                        print(f"[RAG] Using local LLM: {preferred} (via ollama)")
                        return preferred
        except FileNotFoundError:
            pass

        print("[RAG] No local LLM found — showing retrieved context only.")
        print("      Install ollama: https://ollama.ai  then: ollama pull llama3")
        return None

    def _generate_with_ollama(self, model: str, prompt: str) -> str:
        import subprocess
        result = subprocess.run(
            ["ollama", "run", model],
            input=prompt, capture_output=True, text=True, timeout=60
        )
        return result.stdout.strip() if result.returncode == 0 else ""

    def answer(self, query: str) -> str:
        # Special live-data queries
        if any(w in query.lower() for w in ["training", "loss", "epoch", "checkpoint"]):
            status = get_training_status(self.root)
            extra = f"\n\n[Live Training Status]\n{status}"
        else:
            extra = ""

        # Retrieve relevant chunks
        chunks = self.retrieve(query, k=6)

        context = "\n\n---\n\n".join(
            f"[{c['file']}]\n{c['content'][:600]}"
            for c in chunks
        )

        # Try to generate with local LLM
        llm = self._try_load_llm()
        if llm:
            prompt = f"""You are an expert AI assistant for the DriveVLM-mini autonomous driving project.
Answer the following question based on the provided codebase context.
Be concise and technical. Reference file paths and function names when relevant.

Context:
{context}
{extra}

Question: {query}

Answer:"""
            response = self._generate_with_ollama(llm, prompt)
            if response:
                return response

        # Fallback: show retrieved context with simple extraction
        lines = [f"Retrieved context for: {query}\n"]
        for i, c in enumerate(chunks[:4], 1):
            lines.append(f"[{i}] {c['file']}")
            lines.append(c["content"][:400])
            lines.append("")
        if extra:
            lines.append(extra)
        lines.append("\n(Install ollama + llama3 for AI-generated answers)")
        return "\n".join(lines)

    def chat(self):
        print("\n" + "=" * 60)
        print("  DriveVLM-mini AI Assistant")
        print("  RAG over codebase + papers + live training status")
        print("=" * 60)
        print("Type your question. Commands: 'status', 'papers', 'quit'")
        print()

        while True:
            try:
                query = input("assistant> ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nBye!")
                break

            if not query:
                continue
            if query.lower() in ("quit", "exit", "q"):
                break
            if query.lower() == "status":
                print(get_training_status(self.root))
                continue
            if query.lower() == "papers":
                for p in PAPER_SUMMARIES:
                    print(f"  - {p['title']}")
                continue
            if query.lower() == "reindex":
                self.build_index()
                continue

            t0 = time.perf_counter()
            response = self.answer(query)
            elapsed  = time.perf_counter() - t0

            print(f"\n{response}")
            print(f"\n[{elapsed:.2f}s]\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="DriveVLM-mini AI Assistant")
    p.add_argument("--query",   default="", help="Single query (non-interactive)")
    p.add_argument("--reindex", action="store_true", help="Rebuild the RAG index")
    p.add_argument("--root",    default=str(Path(__file__).parent.parent))
    args = p.parse_args()

    root      = Path(args.root)
    assistant = DriveAssistant(root)

    if args.reindex:
        assistant.build_index()
        return

    assistant.load_index()

    if args.query:
        print(assistant.answer(args.query))
    else:
        assistant.chat()


if __name__ == "__main__":
    main()
