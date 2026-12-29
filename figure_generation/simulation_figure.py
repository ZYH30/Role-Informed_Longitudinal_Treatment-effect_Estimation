"""Redraw the combined simulation figure from the archived simulation results.

Usage from the supplement root:
    python figure_generation/simulation_figure.py --out simulations.pdf

All lengths use PDF points from the top left. The two Liberation Sans fonts and
their license accompany this script. Only Python and ReportLab are required.
"""

import argparse
import csv
from math import sqrt, exp, pi
import json
from pathlib import Path

from reportlab.lib.colors import Color, HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parent
W, H = 487, 417
FONT, BOLD = 'LiberationSans', 'LiberationSans-Bold'
for face, weight in [(FONT, 'Regular'), (BOLD, 'Bold')]:
    font_path = ROOT / 'fonts' / ('LiberationSans-' + weight + '.ttf')
    fm.registerFont(TTFont(face, str(font_path)))

INK, TEXT, AXIS = '#20364A', '#344F60', '#718494'
GRID, WHITE, SHADE = '#DBE5EB', '#FFFFFF', '#ECF7F6'
TEAL, PEACH, VIOLET = '#18A99D', '#F18954', '#8274CC'
SEA, BRICK, PURPLE = '#007E79', '#C25624', '#6755B3'
BLUE, COBALT = '#4C96CE', '#236DA5'
PALE, NEUTRAL = '#EFF4F7', '#EFF2F4'


def color(value):
    return HexColor(value) if isinstance(value, str) else value


def text(x, y, value, size=7.1, ink=TEXT, anchor='l', bold=False, halo=None):
    txt = str(value)
    face = BOLD if bold else FONT
    width = fm.stringWidth(txt, face, size)
    x -= {'c': 0.5, 'l': 0, 'r': 1}[anchor] * width
    assert -.05 <= x and x + width <= W + .05 and .3 * size < y < H - .3 * size, (
        txt, x, x + width, y)
    if halo:
        rect(x - .8, y - .5 * size, width + 1.6, size, halo)
    pdf.setFillColor(color(ink))
    pdf.setFont(face, size)
    pdf.drawString(x, H - y - .35 * size, txt)


def mid(x, y, s, size=7.1, ink=TEXT, bold=False, halo=None):
    text(x, y, s, size, ink, 'c', bold, halo)


def vertical(x, y, s, size=7, ink=TEXT):
    pdf.saveState()
    pdf.translate(x, H - y)
    pdf.rotate(90)
    pdf.setFillColor(color(ink))
    pdf.setFont(FONT, size)
    pdf.drawCentredString(0, -.34 * size, s)
    pdf.restoreState()


def sign(v, places=2):
    return f'{v:+.{places}f}'.replace('-', '−')


def tick(n):
    return str(n).replace('-', '−')


def line(x1, y1, x2, y2, ink=GRID, width=.5, dash=None):
    pdf.setStrokeColor(color(ink))
    pdf.setLineWidth(width)
    if dash:
        pdf.setDash(dash)
    pdf.line(x1, H-y1, x2, H-y2)
    if dash:
        pdf.setDash()


def rect(x, y, width, height, ink):
    pdf.setFillColor(color(ink))
    pdf.rect(x, H - y - height, width, height, stroke=0, fill=1)


def disk(x, y, r, ink, stroke=None, width=.6):
    pdf.setFillColor(color(ink))
    if stroke:
        pdf.setStrokeColor(color(stroke))
        pdf.setLineWidth(width)
    pdf.circle(x, H-y, r, fill=1, stroke=int(bool(stroke)))


def marker(x, y, ink, square=False, r=2.0, hollow=False, width=.88):
    face = WHITE if hollow else ink
    if square:
        pdf.setFillColor(color(face))
        pdf.setStrokeColor(color(ink))
        pdf.setLineWidth(width)
        pdf.rect(x-r, H-y-r, 2*r, 2*r, stroke=1, fill=1)
    else:
        disk(x, y, r, face, ink, width)


def title(x, y, key, phrase):
    text(x, y-.4, key, 10.8, INK, bold=True)
    text(x+13.3, y, phrase, 8.96, INK, bold=True)


def mix(c, f=.5, paper=WHITE):
    return Color(*(u * f + v * (1 - f)
                   for u, v in zip(color(c).rgb(), color(paper).rgb())))


def path(points, stroke=None, width=.7, fill=None, opacity=1):
    pdf.saveState()
    track = pdf.beginPath()
    track.moveTo(points[0][0], H-points[0][1])
    for x, y in points[1:]:
        track.lineTo(x, H-y)
    if fill:
        track.close()
        pdf.setFillColor(color(fill))
        if opacity < 1:
            pdf.setFillAlpha(opacity)
    if stroke:
        pdf.setStrokeColor(color(stroke))
        pdf.setLineWidth(width)
    pdf.drawPath(track, fill=int(bool(fill)), stroke=int(bool(stroke)))
    pdf.restoreState()


def diamond(x, y, r, c):
    path([(x-r,y), (x,y-r), (x+r,y), (x,y+r)], WHITE, .65, c)




def rows(idx, stem):
    filename = ROOT / 'inputs' / ('fig' + str(idx)) / (stem + '.csv')
    with filename.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


RESULTS = ROOT.parent / 'results_reference'
LOAL = 'loal_algorithmic_adaptation'
LINEAR = 'v2_dynamic_role_safe_abstain'
METHOD = 'v3_protected_maxcal_joint_rescue'
EST = 'dr_sq_hnteg_ooa_fv_v1'
DS = 'longitudinal_double_selection'
ALTS = [
    (DS, 'Double selection'),
    (LOAL, 'LOAL'),
    ('observed_full_history', 'Full history'),
    ('fused_loal_adaptation', 'Fused LOAL'),
    (LINEAR, 'No rescue'),
    ('v3_safe_standard_g', 'Standard g'),
    ('dynamic_covariate_balancing', 'Balancing'),
]


def mean(vals):
    return sum(vals) / len(vals)


def rmse(vals):
    return sqrt(mean([v*v for v in vals]))


def roles():
    """Join paired bootstrap gains and the independent role metrics by setting."""
    role = {(r['cell_id'], r['method']): r for r in rows(4,'Supplement_role_by_cell')}
    intervals = sorted(rows(4,'role_gain_intervals'), key=lambda r: r['cell_id'])
    labels = ('Strong nonlinear', 'Threshold', 'U-shaped', 'Interaction',
              'Weak main effect', 'Lagged')
    records = []
    assert len(intervals) == len(labels)
    for name, g in zip(labels,intervals):
        assert g['candidate'] == METHOD and g['strongest_external'] == LOAL
        assert int(g['replications']) == 40
        base, linear, full = [role[g['cell_id'], m] for m in (LOAL,LINEAR,METHOD)]
        assert float(full['confounder_recall_mean']) == 1
        for var in ('instrument', 'collider'):
            key = var + '_inclusion_rate_mean'
            assert abs(float(full[key])-float(linear[key])) < 1e-8
        f0, f1, f2 = [float(r['macro_f1_mean']) for r in (base,linear,full)]
        retention = float(linear['confounder_recall_mean'])
        gain, low, high = [float(g[k]) for k in
                           ('mean_macro_f1_gain','bootstrap_ci_lower','bootstrap_ci_upper')]
        assert abs(f2-f0-gain)<1e-8 and 0 < low < gain < high
        records.append((name,retention,f0,f1,f2,gain,low,high))
    with (RESULTS/'roles'/'v3_confirmation_role_gate.json').open() as stream:
        gate = json.load(stream)
    average = [mean(list(r)) for r in list(zip(*records))[1:6]]
    assert abs(average[-1]-gate['d2_mean_macro_f1_gain']) < 1e-7
    records.append(('Overall', *average, gate['d2_bootstrap_ci_lower'],
                    gate['d2_bootstrap_ci_upper']))
    return records


def top():
    title(.4,5.7,'a','Confounders retained for adjustment')
    title(232,5.7,'b','Role macro-F1 across treatment mechanisms')
    for xx,col,txt in [(2.8,'#A6CFE7','Before nonlinear check'),
                       (100.2,TEAL,'Additional retention')]:
        rect(xx,16,8,5.7,col)
        text(xx+12,18.8,txt,7.1,INK)
    for j, (x,label) in enumerate([(234,'LOAL'), (269,'Without check'), (330,'RILTE')]):
        if j == 0:
            disk(x,18.8,2.1,VIOLET)
        elif j == 1:
            marker(x,18.8,BRICK,True,1.79,True,.84)
        else:
            diamond(x,18.8,3.35,SEA)
        text(x+5,18.8,label,7.1,INK)
    mid(424.5,18.8,'Gain vs LOAL (95% CI)',7.21,INK,True)
    xa = lambda t: 72.5 + 141*t
    xb = lambda t: 234.8 + 112.6*(t-.3)/.7
    xc = lambda t: 365 + 89*(t-.375)/.25
    for f,ticks,fmt in [(xa,[0,.25,.5,.75,1],lambda t:f'{t*100:.0f}%'),
                        (xb,[.3,.5,.7,.9],lambda t:f'{t:.1f}'),
                        (xc,[.4,.5,.6],lambda t:f'+{t:.1f}')]:
        for t in ticks:
            line(f(t),26.8,f(t),110.8,GRID,.42)
            mid(f(t),117.3,fmt(t),6.82)
    line(1.5,96.45,486,96.45,'#BDD0D8',.58)
    records = roles()
    for k, (label, base, loal, linear, rite, gain, low, high) in enumerate(records):
        y = 31.8 + 11.7*k + (2.25 if k==6 else 0)
        text(2.2,y,label,7.27,INK,bold=k==6)
        rect(xa(0),y-3.88,xa(base)-xa(0),7.76,'#A6CFE7')
        rect(xa(base),y-3.88,xa(1)-xa(base),7.76,'#10998F')
        if .03 < base < .97:
            line(xa(base),y-3.9,xa(base),y+3.9,WHITE,.62)
        text(xa(base)-3.0,y,f'{100*base:.1f}',6.69,INK,'r',k==6)
        if base < .84:
            mid((xa(base)+xa(1))*.5,y,'+'+f'{100*(1-base):.1f}',6.73,WHITE,True)
        line(xb(loal),y,xb(rite),y,'#AECAD9',1.07)
        disk(xb(loal),y,2.38,VIOLET,WHITE,.41)
        # In close pairs shift only vertically. Horizontal positions are exact.
        near_rite = abs(xb(linear)-xb(rite)) < 6.2
        near_loal = abs(xb(linear)-xb(loal)) < 5.2
        yl = y+2.77 if near_rite else (y+2.55 if near_loal else y)
        yr = y-2.64 if near_rite else y
        marker(xb(linear),yl,BRICK,True,1.75,True,.87)
        diamond(xb(rite),yr,3.35,SEA)
        if k == 6:
            text(xb(linear)-4.0,y,f'{linear:.3f}',6.77,BRICK,'r',True,WHITE)
            text(xb(loal)+5,y,f'{loal:.3f}',6.77,PURPLE,bold=True,halo=WHITE)
            text(xb(rite)-5.2,y,f'{rite:.3f}',6.77,SEA,'r',True,WHITE)
        col = SEA if k==6 else COBALT
        line(xc(low),y,xc(high),y,col,1.11)
        for v in (low,high):
            line(xc(v),y-1.78,xc(v),y+1.78,col,.81)
        if k==6:
            diamond(xc(gain),y,4.05,SEA)
        else:
            disk(xc(gain),y,2.52,BLUE,WHITE,.64)
        text(482.9,y,sign(gain,3),7.01,col,'r',k==6)


def paired_errors():
    """Errors per 1,000 in the same 30 simulated datasets for each method."""
    stored = rows(5,'effect_estimates')
    estimates = {}
    for row in stored:
        key = (row['cell_id'],row['method'],int(row['replication']))
        assert key not in estimates
        e = float(row['estimate']) - float(row['truth'])
        assert abs(e - float(row['error'])) < 1e-9
        estimates[key] = (1000*e, row['base_seed'], row['estimation_data_seed'])
    assert len(estimates) == 960
    summaries = sorted(rows(5,'effect_headline'),key=lambda r:r['cell_id'])
    result = []
    for item in summaries:
        setting = item['cell_id']
        vals = {}
        for method in [EST]+[m for m,_ in ALTS]:
            matched = [estimates[setting,method,j] for j in range(30)]
            assert all(matched[j][1:] == estimates[setting,EST,j][1:] for j in range(30))
            vals[method] = [v[0] for v in matched]
        best = min(ALTS,key=lambda pair:rmse(vals[pair[0]]))[0]
        assert best == item['strongest_feasible_method']
        drops = {m:1-rmse(vals[EST])/rmse(vals[m]) for m,_ in ALTS}
        wins = {m:sum(abs(x)<abs(y) for x,y in zip(vals[EST],vals[m])) for m,_ in ALTS}
        assert abs(drops[best]-float(item['relative_rmse_improvement']))<1e-9
        result.append((vals,best,drops,wins))
    assert len(result) == 4
    assert sum(win[b] for _,b,_,win in result)==90
    return result




def density(errors, z, bandwidth=5.):
    """Kernel density of the signed errors. Bandwidth is per 1,000."""
    return sum(exp(-.5*((z-e)/bandwidth)**2) for e in errors) / (len(errors)*sqrt(2*pi)*bandwidth)


def profiles(data):
    for j,(values,other,drops,wins) in enumerate(data):
        a,b = values[other],values[EST]
        assert len(a)==len(b)==30 and min(a+b)>-50 and max(a+b)<50
        yield j, a, b, ('LOAL' if other==LOAL else 'DS'), drops[other], wins[other]




def vprofile(x, y, values, side, ink, outline):
    """One half of a shared-scale violin, with empirical quartiles."""
    def edge(v):
        return (x + side*329*density(values, v), y(v))
    samples = [j/5 for j in range(-250,251)]
    pts = [edge(z) for z in samples]
    assert max(abs(px-x) for px,py in pts) < 22
    path([(x, y(-50))] + pts + [(x, y(50))], fill=mix(ink,.47))
    s = sorted(values)
    low, median, high = (s[7]*.75+s[8]*.25, (s[14]+s[15])*.5, s[21]*.25+s[22]*.75)
    core = [edge(low+(high-low)*j/60) for j in range(61)]
    path([(x,y(low))]+core+[(x,y(high))], fill=mix(ink,.94))
    show = [i for i,(u,_) in enumerate(pts) if abs(u-x)>.15]
    path(pts[min(show):max(show)+1],outline,.79)
    line(x,y(median),edge(median)[0],y(median),WHITE,1.03)


def halfkey(x,y,side,ink):
    def p(t):
        return (x+side*5.64*exp(-.5*(t/1.83)**2), y+t)
    path([p(t/10) for t in range(-49,50)] + [(x,y+4.9),(x,y-4.9)],fill=mix(ink,.5))
    path([p(t/10) for t in range(-17,18)] + [(x,y+1.7),(x,y-1.7)],fill=ink)
    line(x,y,p(0)[0],y,WHITE,.62)


def magnitude(data):
    title(.4,132,'c','Signed errors in causal effect estimates')
    halfkey(8.3,145,-1,PEACH)
    text(12.3,145,'Best alternative',7.10,INK)
    halfkey(70.9,145,1,TEAL)
    text(80,145,'RILTE',7.08,INK)
    halfkey(116.5,145,-1,BLUE)
    halfkey(116.5,145,1,BLUE)
    text(126.2,145,'Middle 50% and median',7.02,INK)
    y = lambda z: 202.9-z*.79
    vertical(4.2,202.9,'Signed error per 1,000',7.23,TEXT)
    for val in [40,20,0,-20,-40]:
        text(23.15,y(val),tick(val),6.84,TEXT,'r')
        line(26,y(val),214.2,y(val),GRID if val else '#789AAF',.44 if val else .65)
    for j,a,b,ref,drop,wins in profiles(data):
        x = 48.3+47.66*j
        label = 'E'+str(j+1)
        lhs, rhs = fm.stringWidth(label,BOLD,7.35), fm.stringWidth(ref,BOLD,7.0)
        xmid = x + (lhs-rhs)/2
        text(xmid-4.35,157.35,label,7.35,INK,'r',True)
        mid(xmid,157.35,'·',8.1,TEXT,True)
        text(xmid+4.35,157.35,ref,7.0,BRICK,'l',True)
        vprofile(x-.33,y,a,-1,PEACH,'#E17E47')
        vprofile(x+.33,y,b,1,TEAL,'#038F85')
        line(x,y(50),x,y(-50),'#C2D1D8',.41)
        mid(x-10.75,248.46,f'{rmse(a):.2f}',6.96,BRICK,True)
        mid(x+10.9,248.46,f'{rmse(b):.2f}',6.96,SEA,True)
        mid(x,261.05,'−'+f'{100*drop:.1f}%',8.31,SEA,True)
    text(2.2,248.46,'RMSE',6.85,TEXT,bold=True)
    text(2.2,261.05,'Change',6.74,TEXT,bold=True)


def sector(xx,yy,r,number,selected=False):
    """Clockwise sweep encodes the proportion of matched wins."""
    assert 0 <= number <= 30
    z = max(0, (number - 15)/15)
    col = TEAL if selected else mix('#2C7EBA',z,'#A7CFE7')
    if selected:
        disk(xx,yy,r+1.02,WHITE,SEA,.63)
    disk(xx,yy,r,'#E7ECF1')
    if number==30:
        disk(xx,yy,r,col)
    else:
        pdf.setFillColor(color(col))
        pdf.wedge(xx-r,H-yy-r,xx+r,H-yy+r,90,-360*number/30,fill=1,stroke=0)


def consistency(data):
    title(232,132,'d','Paired wins against seven alternatives')
    text(234.2,145,'Wins per 30 pairs',7.07,INK)
    for xx,n in [(298,15),(324.8,22),(351.6,30)]:
        sector(xx,145,4.12,n)
        text(xx+6.9,145,n,6.92,TEXT)
    sector(380.5,145,4.12,21,True)
    text(389,145,'Best alternative per setting',7.04,SEA)
    centers=[307.4+23.05*i for i in range(4)]
    for k,x in enumerate(centers):
        mid(x,157.1,'E'+str(k+1),7.15,INK,True)
    text(234.2,157.1,'Comparator',7.13,INK,bold=True)
    mid(414.65,157.1,'Wins / 120',7.03,INK,True)
    text(483,157.1,'Mean ΔRMSE',6.94,INK,'r',True)
    for j,(m,label) in enumerate(ALTS):
        y=169.5+j*13.02
        text(234.2,y,label,7.05,INK)
        for k,(_,b,d,w) in enumerate(data):
            sector(centers[k],y,4.79,w[m],m==b)
        total=sum(w[m] for _,_,_,w in data)
        drop=mean([d[m] for _,_,d,w in data])
        mid(414.65,y,str(total),6.98,INK)
        text(483,y,'−'+f'{drop*100:.1f}%',7.15,INK,'r',False)
    line(234.2,255.8,485.5,255.8,'#B7CBD8',.57)
    text(234.2,262.35,'Best per setting',7.09,INK,bold=True)
    for k,(_,b,d,w) in enumerate(data):
        mid(centers[k],262.35,str(w[b]),7.24,SEA,True)
    count = sum(w[b] for _,b,_,w in data)
    agg = mean([d[b] for _,b,d,_ in data])
    mid(414.65,262.35,str(count),7.28,SEA,True)
    text(483,262.35,'−'+f'{agg*100:.1f}%',7.28,SEA,'r',True)


def middle():
    data = paired_errors()
    magnitude(data)
    consistency(data)


def ribbon(x1, x2, y1, y2, height, ink):
    """A count-preserving connection between the design and decision columns."""
    t = (x2-x1)*.44
    p = pdf.beginPath()
    p.moveTo(x1,H-y1)
    p.curveTo(x1+t,H-y1,x2-t,H-y2,x2,H-y2)
    p.lineTo(x2,H-y2-height)
    p.curveTo(x2-t,H-y2-height,x1+t,H-y1-height,x1,H-y1-height)
    p.close()
    pdf.setFillColor(color(ink))
    pdf.drawPath(p,stroke=0,fill=1)


def decisions():
    title(.4,280.6,'e','Source decisions across 500 site pairs')
    data = {r['scenario'][:3]:r for r in rows(6,'Supplement_source_all_comparators')
            if r['method']=='hs_iut_omt'}
    maxrates = {r['scenario'][:3]:float(r['pass_rate']) for r in
                rows(6,'Supplement_source_all_comparators') if r['method']=='hs_omt'}
    order = ['S00','S02','S01','S08','S09','S03','S04','S05','S06','S07']
    assert sorted(order)==sorted(data)
    counts = []
    for k in order:
        row = data[k]
        assert int(row['replications']) == 50
        vals = [50*float(row[key+'_rate']) for key in ('pass','uncertain','fail')]
        assert all(abs(round(v)-v)<1e-7 for v in vals) and round(sum(vals))==50
        counts.append([round(v) for v in vals])
    totals = [sum(group) for group in zip(*counts)]
    assert totals == [113,139,248]
    assert sum(x[0] for x in counts[5:])==0 and sum(x[1] for x in counts[3:5])==100
    others = [round(maxrates[i]*50) for i in order]
    assert sum(others)==55 and not any(others[3:])
    scale = .128
    names = ['Stable','Policy shift','Case mix','Low overlap','Hidden history',
             'Testing, moderate','Testing, strong','Values, moderate',
             'Values, strong','Combined shift']
    x0,x1 = 94,166.1
    nodes = (TEAL,'#8C9FBE',PEACH)
    darks = (SEA,'#5D7095',BRICK)
    y0 = 299.7
    length = 112.1
    space = (length-500*scale)/2
    dest = [y0,y0+totals[0]*scale+space,y0+(totals[0]+totals[1])*scale+2*space]
    initial = dest[:]
    text(2.2,293.2,'Per 50 pairs',6.91,TEXT,bold=True)
    mid(53.5,293.2,'Max',6.94,PURPLE,True)
    mid(78.6,293.2,'RILTE',6.98,SEA,True)
    step = (length-50*scale)/9
    for start,end in ((3,4),(5,9)):
        ya,yb = [y0+step*j+25*scale for j in (start,end)]
        assert all(counts[q][0] == others[q] == 0 for q in range(start,end+1))
        mid(73.6,(ya+yb)/2,'0/'+str((end-start+1)*50),7.05,TEXT,True)
        path([(89,ya),(86.5,ya),(86.5,yb),(89,yb)],AXIS,.6)
    text(174.1,293.2,'Decision',7.2,INK,bold=True)
    for j,lab in enumerate(names):
        yy = y0+(length-50*scale)*j/9
        midy = yy+25*scale
        text(2.2,midy,lab,6.98,INK)
        if j<3:
            mid(53.5,midy,others[j],7.15,PURPLE,True)
            line(60,midy,70.8,midy,AXIS,.64)
            path([(71.1,midy),(67.9,midy-1.43),(67.9,midy+1.43)],fill=AXIS)
            mid(78.6,midy,counts[j][0],7.29,SEA,True)
        for i,n in enumerate(counts[j]):
            if n==0: continue
            height=n*scale
            ribbon(x0,x1,yy,dest[i],height,mix(nodes[i],.55 if i==0 else .44))
            rect(x0-3.5,yy,3.5,height,nodes[i])
            yy += height
            dest[i] += height
    for i,(txt,n,yy) in enumerate(zip(('Qualified','Unresolved','Incompatible'),totals,initial)):
        assert abs(dest[i]-yy-n*scale)<1.e-6
        rect(x1,yy,3.9,n*scale,nodes[i])
        text(174.1,yy+.5*n*scale-4.12,txt,7.44,darks[i],bold=True)
        text(174.1,yy+.5*n*scale+4.4,f'{n} pairs',7.06,INK)


def benefit():
    title(232,280.6,'f','Effect error with selective borrowing')
    for xx,tag,full in ((239.8,'Target only',False),(310.2,'RILTE',True)):
        disk(xx,293.7,2.34,SEA if full else WHITE,SEA if full else PURPLE,.95)
        text(xx+5.5,293.7,tag,7.15,INK)
    text(354.2,293.7,'RMSE per 1,000',7.08,TEXT)
    file = RESULTS/'borrowing'/'v31a_confirmation_target_only_summary.csv'
    with file.open(encoding='utf-8-sig',newline='') as f:
        entries = list(csv.DictReader(f))
    settings = sorted([r for r in entries if r['group_type']=='sentinel'],key=lambda r:r['group'])
    assert len(settings) == 6
    # Order the compatible settings as in panel e.
    settings = [settings[i] for i in (0,2,1,3,4,5)]
    labels = ('Stable','Policy shift','Case mix','Testing shift','Low overlap','Hidden history')
    xpos = lambda z: 295.5+(z-4)*9.4
    for v in (4,8,12,16):
        line(xpos(v),306.5,xpos(v),399.5,GRID,.47)
        mid(xpos(v),407.5,str(v),6.9,TEXT)
    mid(428,306,'Reduction',6.91,TEXT,True)
    mid(466.6,306,'Borrowed',6.91,TEXT,True)
    line(234.2,356.1,486,356.1,'#C3D2DB',.55)
    for i,(label,r) in enumerate(zip(labels,settings)):
        n = int(r['tasks'])
        m = round(float(r['candidate_borrowing_rate'])*n)
        a,b = [1000*float(r[method+'_rmse']) for method in ('target_only','candidate')]
        gain = 1-b/a
        assert n==15 and 4<min(a,b) and max(a,b)<16
        assert abs(gain-float(r['relative_rmse_improvement']))<1e-8
        assert (i<3 and gain>0 and m>0) or (not m and abs(a-b)<1.e-8)
        y = 317.1+i*15.6
        text(234.2,y,label,7.15,INK)
        line(xpos(4),y,xpos(16),y,GRID,.38)
        if m:
            line(xpos(b),y,xpos(a),y,TEAL,1.65)
            path([(xpos(b)+.35,y),(xpos(b)+5.1,y-2.57),(xpos(b)+5.1,y+2.57)],fill=TEAL)
        disk(xpos(a),y,2.42 if m else 3.33,WHITE,PURPLE,.93)
        disk(xpos(b),y,2.21 if m else 1.72,SEA)
        mid(428,y,f'{100*gain:.1f}%' if m else '0%',7.31,SEA if m else TEXT,bool(m))
        mid(466.6,y,f'{m}/{n}',7.0,INK)
    for group in ['overall','PASS','FAIL','UNCERTAIN']:
        r = next(r for r in entries if r['group']==group)
        subset = {'overall':settings,'PASS':settings[:3],'FAIL':settings[3:4],
                  'UNCERTAIN':settings[4:]}[group]
        for key in ('candidate_rmse','target_only_rmse'):
            assert abs(float(r[key])-rmse([float(q[key]) for q in subset]))<1.e-8


def bottom():
    decisions()
    benefit()


def main():
    global pdf
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('simulations.pdf'))
    target = parser.parse_args().out
    target.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(target), pagesize=(W,H), invariant=1,
                        pageCompression=1, initialFontName=FONT)
    pdf.setTitle('Role recovery, longitudinal effect estimation and selective borrowing')
    pdf.setAuthor('Anonymous Authors')
    pdf.setLineJoin(1)
    for draw in (top, middle, bottom):
        pdf.saveState()
        draw()
        pdf.restoreState()
    pdf.showPage()
    pdf.save()


if __name__ == '__main__':
    main()


