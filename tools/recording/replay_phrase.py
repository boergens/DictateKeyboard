#!/usr/bin/env python3
"""A word out of a report of the keyboard, read again press by press by the language model alone.

    replay_phrase.py <report>/recent.jsonl <which word, -1 for the last> <out.json> [note about the writer]

What comes out is for replay_video.py to draw. The presses and their moments are those of the recording; the model is
run here, by the `decode` that tools/llm-eval/decode.cpp makes. It is looked for, with models/, in the folder that
KEYBOARD_LLM names, by default ../llm beside the repository.
"""
import json, os, pathlib, subprocess, sys

ROOT = pathlib.Path(os.environ.get('KEYBOARD_LLM') or pathlib.Path(__file__).resolve().parents[3] / 'llm')
NOTE = (sys.argv[4] + '\n' if len(sys.argv) > 4 else '') + 'Chat between friends:\n'


def scene(path, which):
    L=[json.loads(l) for l in open(path) if l.strip()]
    ends=[i for i,l in enumerate(L) if l['e']=='word']; at=ends[which]; end=L[at]
    keys=[l for l in L[:at] if l['e']=='keys'][-1]['keys']; unit=next(k[3] for k in keys if k[0]>=32)
    c={chr(k[0]).lower():[(k[1]+k[3]/2)/unit,(k[2]+k[4]/2)/unit] for k in keys if 32<k[0]<123 and chr(k[0]).isalpha()}
    downs={l['t']:l for l in L if l['e']=='down'}
    presses=[]
    for ch,(x,y,h,t) in zip(end['typed'],end['presses']):
        counts=min((l['t'] for l in L if l['e']=='key' and l['t']>=t and l['code']==ord(ch)),default=t+80)
        presses.append(dict(char=ch,x=x,y=y,down=t,counts=counts))
    space=[l for l in L[:at] if l['e']=='down' and l.get('key')==32][-1]
    # What stood before the word, as the decision log of the same report has it.
    line=open(pathlib.Path(path).parent/'decision-log.txt').read().rstrip('\n').split('\n')[-1]
    text=next(w for w in json.loads(line[line.index('{'):])['words'] if w['typed']==end['typed'])['before']
    q=[dict(text=text.rstrip(),keys=''.join(p['char'] for p in presses[:n]).lower(),points=[v for p in presses[:n] for v in (p['x'],p['y'])],open=True) for n in range(1,len(presses)+1)]
    q.append({**q[-1],'open':False})
    feed=json.dumps({'keys':c})+'\n'+'\n'.join(map(json.dumps,q))+'\n'
    r=subprocess.run([str(ROOT/'decode'),str(ROOT/'models/gemma-4-E2B_q4_0-it.gguf'),'1',NOTE,'12','0.8'],input=feed,capture_output=True,text=True,cwd=ROOT)
    return dict(before=text,typed=end['typed'],result=end['result'],keys=[[k[0]]+[v/unit for v in k[1:5]] for k in keys],presses=presses,space=dict(x=space['x']/unit,y=space['y']/unit,down=space['t'],counts=end['t']),answers=[json.loads(l) for l in r.stdout.splitlines()])
if __name__=='__main__':
    s=scene(sys.argv[1],int(sys.argv[2])); json.dump(s,open(sys.argv[3],'w'),ensure_ascii=False)
    print(repr(s['before'][-60:]),s['typed'],s['result'])
    for p,a in zip(s['presses']+[{'char':'␣'}],s['answers']): print(p['char'],a['runs'],[(''.join(w[4]).strip(),'|'.join(x.strip() for x in w[4]),round(w[1],1),round(w[2],1)) for w in a['words'][:4]])
