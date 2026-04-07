"""Quick embedding sanity test — verifies live OpenAI API calls work."""
import os
import sys

# Load .env
env_file = os.path.join(os.path.dirname(__file__), "..", ".env")
if os.path.exists(env_file):
    with open(env_file) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ[k.strip()] = v.strip().strip('"')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.service.data.query_repository import QueryRepository
from src.service.environment.episode_manager import EpisodeManager

repo = QueryRepository()
em = EpisodeManager(query_repository=repo)
print("Embedding mode:", em.mode)

q = repo.sample_random_query()
print("Query:", q.query_text[:80], "...")
vec = em.encode_query(q.query_text)
print("Embedding shape:", vec.shape)
norm = float((vec ** 2).sum() ** 0.5)
print("Embedding norm:", round(norm, 4))
print("First 5 values:", vec[:5].tolist())

if vec.shape[0] == 256 and norm > 0:
    print("\nPASS: Live OpenAI embedding works (no cache)!")
    sys.exit(0)
else:
    print("\nWARN: zero vector or wrong shape — likely TF-IDF fallback")
    sys.exit(1)

