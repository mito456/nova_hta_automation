#!/usr/bin/env python3
"""Verify final evidence packet."""
import json

with open('data/example_evidence_packet_final.json') as f:
    p = json.load(f)

print('=== FINAL EVIDENCE PACKET ===')
print(f'Precedents (cases): {len(p["precedents"])}')
print(f'Evidence passages: {len(p["retrieved_evidence"])}')
print(f'Retrieval warnings: {len(p["retrieval_warnings"])}')
print(f'Quality metrics: {p["retrieval_quality"]}')

print('\n=== PACKET VALIDATION ===')
print('✓ Asset present:', bool(p.get('asset')))
print('✓ Precedents present:', bool(p.get('precedents')))
print('✓ Retrieved evidence present:', bool(p.get('retrieved_evidence')))
print('✓ Source provenance present:', bool(p['retrieved_evidence'][0].get('source')) if p['retrieved_evidence'] else False)
print('✓ Retrieval quality metrics present:', bool(p.get('retrieval_quality')))
print('✓ All core fields in asset:', all(k in p['asset'] for k in ['asset_id', 'asset_name', 'therapy_area']))
