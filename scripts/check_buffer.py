#!/usr/bin/env python3
"""Check the shape of an existing DAgger buffer."""
import pickle, sys
path = sys.argv[1] if len(sys.argv) > 1 else "data/dagger_buffer.pkl"
with open(path, "rb") as f:
    d = pickle.load(f)
print(f"Obs shape: {d['observations'].shape}")
print(f"Actions shape: {d['actions'].shape}")
print(f"Rewards shape: {d['rewards'].shape}")
print(f"Transitions: {len(d['observations'])}")

