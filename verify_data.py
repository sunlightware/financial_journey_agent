import json, os

files = [
    'data/customers.json',
    'data/events.jsonl',
    'data/knowledge_base.jsonl',
]

all_ok = True
for f in files:
    if not os.path.exists(f):
        print(f'❌ MISSING: {f}')
        all_ok = False
        continue
    size = os.path.getsize(f) / 1024
    lines = sum(1 for _ in open(f))
    print(f'✅ {f:<40}  {size:8.1f} KB  {lines:6d} records')

if all_ok:
    print('\n✅ All data files present — ready to proceed.')
else:
    print('\n❌ Run python generate_all.py --output ./data to regenerate missing files.')
