#!/usr/bin/env python3
"""Verify the evidence packet content."""
import json

with open('data/example_evidence_packet.json') as f:
    p = json.load(f)

print(f"Request ID: {p['request_id']}")
print(f"Precedents: {len(p['precedents'])}")
print(f"Evidence passages: {len(p['retrieved_evidence'])}")
print(f"Warnings: {len(p['retrieval_warnings'])}")
print(f"Quality: {p['retrieval_quality']}")

if p['retrieved_evidence']:
    first = p['retrieved_evidence'][0]
    print(f"\nFirst evidence passage:")
    print(f"  Rank: {first.get('rank')}")
    print(f"  Case ID: {first.get('case_id')}")
    print(f"  Chunk ID: {first.get('chunk_id')}")
    print(f"  Text (first 100 chars): {first.get('text', '')[:100]}")
    print(f"  Source: {first.get('source')}")

print(f"\nPacket keys: {list(p.keys())}")
