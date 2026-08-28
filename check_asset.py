#!/usr/bin/env python3
"""Verify final evidence packet asset fields."""
import json

with open('data/example_evidence_packet_final.json') as f:
    p = json.load(f)

print('Asset fields:', list(p['asset'].keys()))
print('Asset:', p['asset'])
