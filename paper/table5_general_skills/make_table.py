#!/usr/bin/env python3
"""Print submitted Table 5 and supplementary Table S13 from saved cells."""
from __future__ import annotations
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def load(p):return json.loads(p.read_text())
SCORES=load(HERE/'results/general_skills.json')['rows']
REPLAY=load(HERE/'results/self_replay.json')['checkpoints']
DETECT={r['run']:r['pct'] for r in load(HERE/'results/detect.json')['rows']}
POINT=load(ROOT/'paper/table3_pointing_accuracy/results.json')
POINT_CHECK=load(HERE/'results/point_decoding_scheme_check.json')
BFCL=load(HERE/'results/bfcl_counts.json')['rows']
PUBLISHED_ONLY={
 'qwen25vl3b':(57.2,84.4),'rexomni':(73.0,82.5),'locate':(64.5,89.8),'moondream':(67.4,88.3),
}
# These four specialist Detect cells are transcribed from the submitted Table 5;
# the specialist Detect run is unavailable in this release.
MAIN=('qwen25vl3b','rexomni','qwen25-3b','locate','moondream',
      'e2b-base','e2b-compact','e2b-replay','q2b-base','q2b-compact','q2b-replay')
SUPP=('e2b-base','e2b-json','q2b-base','q2b-json','e4b-base','e4b-json','e4b-compact',
      'q9b-base','q9b-json','q9b-compact')
FIELDS=('query','ocr','caption','gsm8k','ifeval')
NAMES=('Questions','Reading text','Captions','Math','Instructions')
REPLAY_COLS=('Questions (RealWorldQA)','Reading text (TextVQA)','Captions (Flickr30k CIDEr-D x100)',
             'Math (GSM8K)','Instructions (IFEval strict)')
CALL_ONLY={'rexomni','locate','e2b-compact','q2b-compact','q9b-compact'}
BASE={'e2b':21.4,'e4b':35.9,'q2b':85.5,'q9b':89.1}
LABELS={'e2b-replay':'Gemma 4 E2B + self-replay','q2b-replay':'Qwen3.5-2B + self-replay'}

def tool_score(key):
    counts=BFCL[key]
    simple=Decimal(100)*counts['simple_python']['right']/counts['simple_python']['n']
    if key in CALL_ONLY:return simple
    irrel=Decimal(100)*counts['irrelevance']['right']/counts['irrelevance']['n']
    return (simple+irrel)/2

def row(key):
    tool=tool_score(key)
    if key.endswith('-replay'):
        prefix=key[:3];r=next(v for v in REPLAY.values() if v['label'].startswith('Gemma 4 E2B' if prefix=='e2b' else 'Qwen3.5-2B'))
        skills=[r['columns'][f]['value'] for f in REPLAY_COLS]
        point=r['columns'][next(f for f in r['columns'] if f.startswith('Point (PointArena 782, main decoding'))]['value']
        detect=r['columns'][next(f for f in r['columns'] if f.startswith('Detect (RefCOCOg'))]['value']
        return LABELS[key],point,detect,skills,tool,False
    r=SCORES[key];cells=r['cells'];skills=[cells.get(f,{}).get('display_score',cells.get(f,{}).get('score')) for f in FIELDS]
    if key in PUBLISHED_ONLY: point,detect=PUBLISHED_ONLY[key]
    elif key=='qwen25-3b':point=detect=None
    else:
        prefix,arm=key.split('-',1)
        suffix={'base':'base','json':'json'}.get(arm,'')
        if arm=='compact':
            checked=next(v for k,v in POINT_CHECK.items() if k.startswith({'e2b':'Gemma 4 E2B','e4b':'Gemma 4 E4B','q2b':'Qwen3.5-2B','q9b':'Qwen3.5-9B'}[prefix]+' pointing only'))
            point=100*checked['right']/checked['n'] if 'right' in checked and 'n' in checked else checked['pct']
        else:
            point=POINT[f'{prefix}/{suffix}']['recall']
        detect=BASE[prefix] if arm=='base' else DETECT[key]
    return r['label'],point,detect,skills,tool,key in CALL_ONLY

def fmt(v):return '—' if v is None else f'{v:.1f}'
def fmt_tool_mean(v):
    return str(v.quantize(Decimal('0.1'), rounding=ROUND_HALF_UP))
def emit(keys,columns):
    print('| Model | '+' | '.join(columns)+' |')
    print('|---'+'|---:'*(len(columns))+'|')
    for key in keys:
        label,point,detect,skills,tool,call_only=row(key)
        raw_skills=[SCORES[key]['cells'].get(f,{}).get('score') for f in FIELDS] if key in SCORES else skills
        avg=sum(Decimal(str(v)) for v in raw_skills if v is not None)+tool
        avg=avg/6 if all(v is not None for v in raw_skills) else None
        vals={'Point':point,'Detect':detect,**dict(zip(NAMES,skills)),'Tool calls':tool,'Avg.':avg}
        out=[fmt(vals[c]) for c in columns]
        if 'Tool calls' in columns:
            out[columns.index('Tool calls')]=fmt_tool_mean(tool)
        if call_only and 'Tool calls' in columns:out[columns.index('Tool calls')]+='*'
        print('| '+label+' | '+' | '.join(out)+' |')

def main():
    print('Table 5')
    emit(MAIN,('Point','Detect',*NAMES,'Tool calls','Avg.'))
    print('\nTable S13 (part 1 of 2)')
    emit(SUPP,('Point','Detect','Questions','Reading text','Captions'))
    print('\nTable S13 (part 2 of 2)')
    emit(SUPP,('Math','Instructions','Tool calls','Avg.'))
    print('\n* Call set only. All BFCL cells use exact stored counts. Specialist Detect values are transcribed from the submitted table; their per-answer source is not included.')
if __name__=='__main__':main()
