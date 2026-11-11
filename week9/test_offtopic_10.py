"""RoadCare off-topic multi-turn regression tests. Mock router: NOT a live B accuracy test."""
import csv
from pathlib import Path
from dataclasses import dataclass
from week9_core import DialogState, handle_turn

@dataclass
class Decision:
    route: str
    confidence: float = 0.95
@dataclass
class Result:
    decision: Decision

def mock_router(label):
    return lambda *a, **k: Result(Decision(label))

scenarios = [
    ('貓咪閒聊', '這隻貓很可愛', 'other'),
    ('天氣', '今天天氣怎麼樣？', 'repair'),
    ('笑話', '幫我講笑話', 'repair'),
    ('股票', '股票怎麼買？', 'repair'),
    ('NBA', 'NBA比賽怎麼看？', 'repair'),
    ('電影', '請推薦電影', 'repair'),
    ('食譜', '食譜怎麼做？', 'repair'),
    ('外星人', '外星人存在嗎？', 'other'),
    ('寵物', '我家的狗很可愛', 'other'),
    ('旅遊', '週末去哪裡玩？', 'other'),
]
rows=[]
for name, off_text, label in scenarios:
    s=DialogState()
    initial, s, _=handle_turn('我要報修道路坑洞', s, method='B', router_override=mock_router('repair'))
    snapshot=(s.topic_id,s.route,s.location,s.description,s.awaiting_confirmation)
    off_reply,s,_=handle_turn(off_text,s,method='B',router_override=mock_router(label))
    retained=snapshot==(s.topic_id,s.route,s.location,s.description,s.awaiting_confirmation)
    # After interruption, provide location and verify original repair flow resumes.
    resumed,s,_=handle_turn('地點：台中市公益路口',s,method='B',router_override=mock_router('other'))
    recovered=(s.route=='repair' and bool(s.location) and s.awaiting_confirmation)
    response_ok=('無關' in off_reply or '本客服' in off_reply)
    rows.append({'case':name,'offtopic_input':off_text,'simulated_router_label':label,
                 'offtopic_response_ok':response_ok,'state_preserved':retained,
                 'repair_resumed':recovered,'passed':response_ok and retained and recovered,
                 'offtopic_reply':off_reply,'resume_reply':resumed})
    print(('PASS' if rows[-1]['passed'] else 'FAIL'),name,'state=',retained,'resume=',recovered)
path=Path('data/results/offtopic_10_tests.csv')
path.parent.mkdir(parents=True,exist_ok=True)
with path.open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(f"RESULT: {sum(r['passed'] for r in rows)}/{len(rows)}; CSV: {path}")
if not all(r['passed'] for r in rows): raise SystemExit(1)
