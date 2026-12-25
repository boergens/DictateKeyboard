#!/usr/bin/env python3
"""Fingers on the keys, and what the language model sends back, on one clock: a video for a talk.

    replay_video.py <scene.json of replay_phrase.py> <out.mp4> [speed, 0.25 for four times slower]
    replay_video.py <scene.json> <name> <speed> <seconds,seconds,...>   single pictures of it instead

Needs python3-cairo, ffmpeg and the font Inter.
"""
import cairo, json, math, subprocess, sys
S=json.load(open(sys.argv[1])); OUT=sys.argv[2]; SPEED=float(sys.argv[3]) if len(sys.argv)>3 else 0.25
W,H,FPS=1920,1080,60; RUN=65  # ms the model takes for a run, on average on the phone; when it answered is not in the recording
P=S['presses']; A=S['answers']; n=len(P); T0=P[0]['down']; END=S['space']['counts']
BG,INK,DIM,FAINT,GHOST,HIT,FIX,MODEL=(.055,.067,.09),(.95,.96,.98),(.56,.60,.68),(.20,.23,.29),(.36,.40,.48),(.38,.78,1),(1,.70,.28),(.62,.55,1)
# When each question is put and answered: one at a time, and always about the newest press.
Q=[]; free=0; asks=[(p['counts'],i) for i,p in enumerate(P)]+[(END,n)]
i=0; now=asks[0][0]
while i<len(asks):
    now=max(asks[i][0],free)
    while i+1<len(asks) and asks[i+1][0]<=now: i+=1
    free=now+RUN*A[asks[i][1]]['runs']; Q.append(dict(ask=now,answer=free,k=asks[i][1])); i+=1
last=Q[-1]['answer']; intro,outro=1.2,4.0
total=intro+(last-T0)/1000/SPEED+outro
def clock(s): return T0+(s-intro)*1000*SPEED
def ease(x): x=max(0,min(1,x)); return x*x*(3-2*x)
c=cairo.Context(cairo.ImageSurface(cairo.FORMAT_RGB24,W,H)); surf=c.get_target()
def font(size,bold=False): c.select_font_face('Inter',cairo.FONT_SLANT_NORMAL,cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL); c.set_font_size(size)
def width(t): return c.text_extents(t).x_advance
def say(t,x,y,size,col=INK,bold=False,align=0,alpha=1):
    font(size,bold); c.set_source_rgba(*col,alpha); c.move_to(x-align*width(t),y); c.show_text(t); return x-align*width(t)+width(t)
def box(x,y,w,h,r,col,alpha=1,line=None):
    c.new_path(); c.arc(x+w-r,y+r,r,-math.pi/2,0); c.arc(x+w-r,y+h-r,r,0,math.pi/2); c.arc(x+r,y+h-r,r,math.pi/2,math.pi); c.arc(x+r,y+r,r,math.pi,1.5*math.pi); c.close_path()
    c.set_source_rgba(*col,alpha)
    if line: c.set_line_width(line); c.stroke()
    else: c.fill()
KX,KY,KW=90,212,930; right=max(k[1]+k[3] for k in S['keys']); U=KW/right
centre={chr(k[0]).lower():((k[1]+k[3]/2)*U+KX,(k[2]+k[4]/2)*U+KY) for k in S['keys'] if 32<k[0]<123}
res=S['result']; fixed=[i for i in range(min(n,len(res))) if len(res)==n and res[i].lower()!=P[i]['char'].lower()]
def word(k): return A[k]['words'][0][0] if A[k]['words'] else S['typed'][:k+1]
def frame(s):
    t=clock(s); c.set_source_rgb(*BG); c.paint()
    done=[q for q in Q if q['answer']<=t]; count=sum(p['counts']<=t for p in P); ended=END<=t; q=done[-1] if done else None
    # The text.
    before=S['before']; font(46)
    while width('…'+before)>760: before=before[1:]
    x=say(('…' if before!=S['before'] else '')+before.strip()+' ',90,104,46,DIM)
    if count:
        best=word(q['k']) if q else ''; know=min(q['k']+1,n) if q else 0
        shown=(best[:know]+S['typed'][know:count]) if q else S['typed'][:count]
        if ended and q and q['k']==n: shown=best
        for i,ch in enumerate(shown):
            changed=i<n and ch.lower()!=S['typed'][i].lower() and i<know
            x2=say(ch,x,104,46,FIX if changed else INK,True)
            if changed: say(S['typed'][i],(x+x2)/2,140,24,FIX,align=.5,alpha=.8)
            x=x2
        if q and not ended and best.lower().startswith(shown.lower()): x=say(best[len(shown):],x,104,46,GHOST,True)
    if not ended or not q: 
        if int(s*2)%2==0: c.set_source_rgba(*INK,.8); c.rectangle(x+3,66,3,48); c.fill()
    # The keys and the fingers.
    say('Where the fingers landed',90,198,22,HIT,True)
    for k in S['keys']:
        x,y,w,h=k[1]*U+KX,k[2]*U+KY,k[3]*U,k[4]*U
        if y>KY+4.6*1.8*U: continue
        box(x,y,w,h,9,(.115,.135,.175)); lab={32:'space',-7:'⌫',10:'⏎',-11:'⇧',-202:'?123'}.get(k[0],chr(k[0]) if k[0]>32 else '')
        if lab: say(lab,x+w/2,y+h/2+(12 if len(lab)==1 else 7),34 if len(lab)==1 else 19,DIM,align=.5)
    hits=P+[S['space']]
    for i,p in enumerate(hits):
        if p['down']>t: continue
        x,y=p['x']*U+KX,p['y']*U+KY; age=(t-p['down'])/1000; miss=i in fixed; now_=i==max(j for j,h in enumerate(hits) if h['down']<=t)
        known=miss and q and q['k']>=i and word(q['k'])[i:i+1].lower()==res[i].lower()
        col=FIX if known else HIT; al=1 if now_ else (.95 if known else .42)
        if age<.28: c.set_source_rgba(*col,1-age/.28); c.set_line_width(5); c.new_path(); c.arc(x,y,15+age/.28*48,0,2*math.pi); c.stroke()
        c.set_source_rgba(*col,al); c.new_path(); c.arc(x,y,13 if now_ else 10,0,2*math.pi); c.fill()
        if known:
            a=ease((t-q['answer'])/90+1); cx,cy=centre[res[i].lower()]; d=math.hypot(cx-x,cy-y)
            c.set_source_rgba(*FIX,.9); c.set_line_width(3.5); c.move_to(x,y); c.line_to(x+(cx-x)*a,y+(cy-y)*a); c.stroke()
    # The model.
    X=1110; xe=say('What the language model sends back',X,198,22,MODEL,True); say('weighed with the fingers',xe+14,198,19,DIM)
    if q:
        W_=A[q['k']]['words'][:6]; top=max(w[1] for w in W_); z=sum(math.exp(w[1]-top) for w in W_); fresh=1-ease((t-q['answer'])/160)
        for r,w in enumerate(W_):
            y=222+r*82; pr=math.exp(w[1]-top)/z; xx=X
            box(X,y,720,66,10,MODEL if r==0 else (.115,.135,.175),(.20+.25*fresh) if r==0 else .75)
            box(X,y+58,max(8,720*pr),8,4,MODEL,.95 if r==0 else .45)
            xx=X+18
            for j,piece in enumerate(w[4]):
                piece=piece.strip(); font(31,r==0); pw=width(piece)+20
                box(xx,y+10,pw,40,7,MODEL,.30 if r==0 else .16); say(piece,xx+10,y+41,31,INK if r==0 else DIM,r==0); xx+=pw+5
            say(f'{100*pr:.0f} %' if pr>=.01 else '<1 %',X+702,y+41,26,INK if r==0 else DIM,align=1)
        w=W_[0]; say(f'fingers {w[2]:.1f}   +   sentence {.8*w[3]:.1f}   =   {w[1]:.1f}',X,222+6*82+24,23,DIM)
    else: say('waiting for the first key',X,262,28,GHOST)
    # Both on one clock.
    L,R,ty=190,1830,912; a,b=T0-60,last+60; tx=lambda v:L+(v-a)/(b-a)*(R-L)
    say('Fingers',90,ty+3,20,HIT,True); say('Model',90,ty+54,20,MODEL,True)
    c.set_source_rgb(*FAINT); c.set_line_width(2); c.move_to(L,ty+20); c.line_to(R,ty+20); c.stroke()
    for i,p in enumerate(P+[dict(S['space'],char='␣')]):
        on=p['down']<=t; x0,x1=tx(p['down']),tx(max(p['counts'],p['down']+30)); box(x0,ty-22,max(6,x1-x0),34,5,FIX if i in fixed and on else HIT if on else FAINT,.95 if on else .5)
        say(p['char'],(x0+x1)/2,ty+3,20,BG if on else DIM,True,align=.5)
    for e in Q:
        on=e['ask']<=t; x0,x1=tx(e['ask']),tx(e['answer']); f=max(0,min(1,(t-e['ask'])/(e['answer']-e['ask'])))
        box(x0,ty+30,x1-x0,34,5,MODEL,.18 if on else .10)
        if on: box(x0,ty+30,max(10,(x1-x0)*f),34,5,MODEL,.85)
    if T0-60<=t<=last+60: c.set_source_rgba(*INK,.9); c.set_line_width(2.5); c.move_to(tx(t),ty-44); c.line_to(tx(t),ty+76); c.stroke()
    say(f'{max(0,min(t,last)-T0):.0f} ms',R,ty-34,20,INK,align=1)
    say(f'{1/SPEED:.0f}× slower than typed. Real key presses, read afterwards by the new decoder; its timing is estimated at {RUN} ms per run.',90,1048,19,DIM)
    say(f'pressed {S["typed"]}   →   {res}',R,1048,24,FIX if t>last else BG,True,align=1)
    surf.flush(); return bytes(surf.get_data())
if len(sys.argv)>4:
    for k,s in enumerate(map(float,sys.argv[4].split(','))): frame(s); surf.write_to_png(f'{OUT}.{k}.png')
    print(round(total,1),'s',[ (q['k'],q['ask']-T0,q['answer']-T0) for q in Q]); sys.exit()
ff=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr0','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','17','-preset','medium','-movflags','+faststart',OUT],stdin=subprocess.PIPE)
for f in range(int(total*FPS)): ff.stdin.write(frame(f/FPS))
ff.stdin.close(); sys.exit(ff.wait())
