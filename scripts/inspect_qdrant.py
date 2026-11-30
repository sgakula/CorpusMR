"""Inspect Qdrant collections to see what's stored."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vcmr.config import settings
from vcmr.indexing.qdrant_store import QdrantStore

store = QdrantStore()

print("=" * 80)
print("COLLECTION INFO")
print("=" * 80)
info = store.collection_info()
for name, data in info.items():
    print(f"  {name}: {data}")

print("\n" + "=" * 80)
print("ALL EVENTS (text collection)")
print("=" * 80)
events = store.scroll_all_events()
for i, e in enumerate(events):
    print(f"\n--- Event {i+1}: {e.get('event_id', '?')} ---")
    print(f"  video_id:  {e.get('video_id', '?')}")
    print(f"  time:      {e.get('start_sec', 0):.1f}s - {e.get('end_sec', 0):.1f}s")
    print(f"  caption:   {e.get('caption', '(none)')}")
    print(f"  transcript: {e.get('transcript', '(none)')}")
    print(f"  text_doc:  {e.get('text_document', '(none)')[:200]}...")

print(f"\nTotal events: {len(events)}")

print("\n" + "=" * 80)
print("SUBCLIPS (visual collection) - first 10")
print("=" * 80)
offset = None
subclips = []
result = store.client.scroll(
    collection_name=settings.visual_collection,
    limit=10,
    offset=offset,
    with_payload=True,
    with_vectors=False,
)
points, _ = result
for p in points:
    sc = p.payload
    print(f"  {sc.get('subclip_id', '?')} | event={sc.get('event_id', '?')} | {sc.get('start_sec', 0):.1f}-{sc.get('end_sec', 0):.1f}s")
