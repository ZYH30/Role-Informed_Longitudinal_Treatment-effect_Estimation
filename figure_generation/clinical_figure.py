"""Redraw Figure 3 from the archived clinical summaries.

Usage from the supplement root:
    python figure_generation/clinical_figure.py --out clinical.pdf

All lengths use PDF points from the top left. The two Liberation Sans fonts and
their license accompany this script. No clinical records or fitting needed.
"""

import argparse
import csv
from math import exp
from pathlib import Path

from reportlab.lib.colors import Color, HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parent
W, H = 487, 356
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
OUTCOMES = ('Recorded death', 'Documented hypoglycemia', 'Composite')
LABELS = ('Recorded death', 'Documented hypoglycemia', 'Either event')
CODES = ('recorded_death_by_24h', 'documented_hypoglycemia_lt54', 'primary_outcome')
COHORTS = ('MIMIC-IV', 'eICU')
METHODS = ('sdr', 'incremental_ipw_ht', 'incremental_ipw_hajek', 'gcomp')
CHANNELS = ('rate', 'value')


def rows(stem):
    with (ROOT / 'inputs' / 'fig3' / (stem + '.csv')).open(
        encoding='utf-8-sig', newline=''
    ) as stream:
        return list(csv.DictReader(stream))


contrasts = {(r['Outcome'], r['Database'], r['estimator']): r
             for r in rows('Supplement_clinical_all_estimators')}
hospitals = {r['outcome']: r for r in rows('clinical_hospital_summary')}
folds = {(r['outcome'], int(r['fold'])): r for r in rows('eicu_fold_contrasts')}
monitor = {r['component']: r for r in rows('Table_9_monitoring_process')}
support = {r['component']: r for r in rows('clinical_source_support')}


def risk(outcome, cohort, method='sdr', field='estimate'):
    row = contrasts[OUTCOMES[outcome], COHORTS[cohort], method]
    assert row['contrast'] == 'delta_2_minus_delta_0.5'
    return float(row[field]) * 1000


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


def read_ratios():
    """Use the archived estimates on the ratio scale, including log-scale limits."""
    tables = {}
    key = ('recorded_death_by_end', CODES[1], CODES[2])
    ref = ROOT.parent / 'results_reference'
    for subdir, pattern in [('mimic', 'contrasts_clinical_temporal*.csv'),
                            ('eicu', 'contrasts.csv')]:
        db = int(subdir == 'eicu')
        endpoints = CODES if db else key
        for file in sorted((ref / subdir).glob(pattern)):
            with file.open(encoding='utf-8-sig', newline='') as stream:
                for row in csv.DictReader(stream):
                    if row['outcome'] not in endpoints:
                        continue
                    i = endpoints.index(row['outcome'])
                    j = METHODS.index(row['estimator'])
                    if row['scale'] == 'risk_difference':
                        for field in ('estimate', 'ci_lower', 'ci_upper'):
                            assert abs(1000*float(row[field])-risk(i, db, METHODS[j], field)) < 1e-8
                    if row['scale'] == 'risk_ratio':
                        assert row['contrast'] == 'delta_2_vs_delta_0.5'
                        values = tuple(100*(float(row[k])-1)
                                       for k in ('estimate', 'ci_lower', 'ci_upper'))
                        assert values[1] <= values[0] <= values[2]
                        assert values[0] * risk(i, db, METHODS[j]) > 0
                        assert (i, db, j) not in tables
                        tables[i, db, j] = values
    assert len(tables) == 24
    return tables


def panel_a():
    """Mirrored working-normal profiles for death and documented hypoglycemia.

    Curves show relative profile height exp(-z^2/2), truncated at the
    reported working 95% limits. The curves are not empirical densities.
    """
    title(.35, 5.7, 'a', 'Absolute risk changes per 1,000 stays')
    for left, label, fill, stroke in [(5,'Death',TEAL,SEA), (61,'Hypoglycemia',PEACH,BRICK)]:
        path([(left+u,20.4-5*exp(-.5*((u-5)/2.1)**2)) for u in range(11)],
             stroke, .65, mix(fill,.53))
        text(left+14,18,label,7.35,INK)
    line(157,18,171,18,VIOLET,1.4)
    diamond(164,18,3.1,PURPLE)
    text(175,18,'Either event',7.35,INK)
    x = lambda t: 138 + 36.5*t
    for val in (-2,-1,0,1,2):
        for start, finish in ((25.5,62.6),(73.7,111.2)):
            line(x(val),start,x(val),finish,AXIS if val==0 else GRID,
                 .75 if val==0 else .48, [2.4,1.5] if val==0 else None)
        mid(x(val),68.2,tick(val),7.18,TEXT)
    for db, (vertical_sign, y, n) in enumerate([(-1,51.9,39278),(1,84.6,45282)]):
        d = vertical_sign
        text(1.6,y+d*6.8-5.0,COHORTS[db],7.95,INK,bold=True)
        text(1.6,y+d*6.8+5.0,f'n = {n:,}',7.02,TEXT)
        line(x(-2.63),y,x(2.67),y,'#B8C9D2',.56)
        for i, fill, stroke in ((0,TEAL,SEA),(1,PEACH,BRICK)):
            est, lo, hi, se = [risk(i,db,field=k) for k in ('estimate','ci_lower','ci_upper','se')]
            assert abs((hi-lo)/se - 3.919927969) < .001
            assert -2.63 < lo < est < hi < 2.67
            curve = []
            for k in range(101):
                value = lo+(hi-lo)*k/100
                curve.append((x(value),y+d*17.7*exp(-.5*((value-est)/se)**2)))
            path([(x(lo),y)]+curve+[(x(hi),y)],fill=fill,opacity=.52)
            path(curve,stroke,.93)
            line(x(est),y,x(est),y+d*17.7,stroke,.68)
            line(x(lo),y,x(hi),y,stroke,1.15)
            for v in (lo,hi):
                line(x(v),y-1.45,x(v),y+1.45,stroke,.8)
            disk(x(est),y,2.38,stroke,WHITE,.7)
            mid(x(est),y+d*22.9,sign(est),7.9,stroke,True)
        v, low, high = [risk(2,db,field=k) for k in ('estimate','ci_lower','ci_upper')]
        cy = y-7.15*d
        line(x(low),cy,x(high),cy,VIOLET,1.6)
        for q in (low,high):
            line(x(q),cy-1.8,x(q),cy+1.8,PURPLE,.85)
        diamond(x(v),cy,3.63,PURPLE)
        text(x(high)+4,cy,sign(v),7.25,PURPLE,bold=True)


def panel_b():
    """The colour of each cell is the signed relative risk change."""
    title(244,5.7,'b','Relative risk changes by estimator')
    ratios = read_ratios()
    def shade(v):
        assert abs(v) <= 18
        return mix('#007AC4' if v < 0 else '#FD7030', abs(v)/18, '#EEF3F6')
    for db, start in enumerate((305,397)):
        mid(start+44.6,18,COHORTS[db],7.93,INK,True)
        line(start,24,start+89,24,'#9AB0BF',.5)
        for k, lab in enumerate(('Death','Low','Either')):
            cx = start+14.6+30*k
            mid(cx,30.1,lab,7.08,INK)
            for j in range(4):
                v, lo, hi = ratios[k,db,j]
                cy = (45,61,73.8,86.6)[j]
                hh = 9.14 if not j else 5.93
                rect(cx-14.65,cy-hh,29.3,2*hh,shade(v))
                strong = hi < 0 or lo > 0
                if j == 0:
                    mid(cx,cy-3.62,sign(v,1)+'%',7.07,INK,True)
                ypos = cy + (4.0 if j==0 else 0)
                xpos = lambda val: cx+val*14.65/18
                assert -17.5<lo<v<hi<17.5
                line(cx,ypos-3.55,cx,ypos+3.55, '#8CA1AC',.55)
                line(xpos(lo),ypos,xpos(hi),ypos,INK,.80)
                for tt in (lo,hi):
                    line(xpos(tt),ypos-1.54,xpos(tt),ypos+1.54,INK,.65)
                disk(xpos(v),ypos,1.67,INK if strong else WHITE,INK,.65)
    for j,label in enumerate(('Augmented','HT','Hájek','Plug-in')):
        text(246,(45,61,73.8,86.6)[j],label,7.58,INK,bold=(j==0))
    for j in range(147):
        rect(246+j*.8,99,.86,4.3,shade((j-73)*18/73))
    for dx,t in ((0,'−18%'),(58.8,'0'),(117.6,'+18%')):
        text(246+dx,109.1,t,7.02,TEXT,'c' if dx==58.8 else 'r' if dx else 'l')
    for j, s in enumerate(('95% interval excludes 0','95% interval includes 0')):
        yy = 100.2 + j*9.4
        disk(391,yy,1.94,WHITE if j else INK,INK,.8)
        text(398,yy,s,7.08,INK)
def panel_c():
    """Paired policy risks and signs of the eICU estimates.

    Each 41/40/41 dot array encodes counts, ordered by sign and not by ID.
    """
    title(.35,124.2,'c','Policy risks across 122 eICU hospitals')
    disk(194,124.2,2.26,WHITE,INK,.91)
    text(199.4,124.2,'Halved odds',7.15,INK)
    disk(255.5,124.2,2.62,INK)
    text(261,124.2,'Doubled odds',7.15,INK)
    for x, t, col in [(335.2,'Lower risk',BLUE),(405,'Higher risk',PEACH)]:
        rect(x,121,6.4,6.4,col)
        text(x+10.2,124.2,t,7.15,INK)
    text(2,139,'Risk per 1,000',7.12,INK, bold=True)
    for k,n in enumerate((50,36,36)):
        text(2,151.1+k*11.8,f'Fold {k+1}',7.28,INK)
        text(27.8,151.1+k*11.8,f'({n} sites)',6.99,TEXT)
    text(2,200.4,'By hospital',7.1,INK)
    text(2,212.3,'Omit one site',7.1,INK)
    scales = [(16,21,[16,17,18,19,20,21]), (19,28,[19,22,25,28]),
              (37,43,[37,39,41,43])]
    for i,code in enumerate(CODES):
        left = 65.5+i*144
        width = 128.5
        low, high, ticks = scales[i]
        x = lambda v: left + width*(v-low)/(high-low)
        col = (SEA,BRICK,PURPLE)[i]
        fill = (TEAL,PEACH,VIOLET)[i]
        mid(left+width/2,139,LABELS[i],7.98,col,True)
        for t in ticks:
            line(x(t),145.6,x(t),180.9,GRID,.48)
            mid(x(t),186.1,t,6.97,TEXT)
        for k in range(3):
            y = 151.1+11.8*k
            row = folds[code,k]
            a, b = [1000*float(row[tag]) for tag in ('0.5','2.0')]
            delta = float(row['risk_difference_per_1000'])
            assert abs(delta-b+a) < 1e-7
            assert low <= min(a,b) <= max(a,b) <= high
            line(left,y,left+width,y,GRID,.38)
            line(x(a),y,x(b),y,fill,2.1)
            radius = min(2.33,abs(x(a)-x(b))*.4)
            disk(x(a),y,radius,WHITE,col,.91)
            disk(x(b),y,radius+.37,col,WHITE,.4)
            if max(x(a),x(b)) < left+width-24.3:
                text(max(x(a),x(b))+5.1,y,sign(delta),6.99,col,bold=True,halo=WHITE)
            else:
                text(min(x(a),x(b))-5.1,y,sign(delta),6.99,col,'r',True,WHITE)
        hs = hospitals[code]
        assert int(hs['hospitals']) == 122
        n = int(hs['hospitals'])
        neg = int(hs['hospital_specific_negative'])
        assert neg + int(hs['hospital_specific_positive']) == n
        retained = n*float(hs['loo_direction_retained_fraction'])
        assert abs(retained - round(retained)) < 1e-6
        v, vmin, vmax = [float(hs[f]) for f in
                         ('overall_sdr_contrast','loo_minimum','loo_maximum')]
        assert abs(1000*v-risk(i,1)) < 1e-7
        assert (vmin < 0 < vmax and round(retained)==n-1 and v>0) or (vmax < 0 and round(retained)==n)
        neg_loo = round(retained) if v < 0 else n-round(retained)
        for y,count in [(200.4,neg),(212.3,neg_loo)]:
            dots = sorted([(h+.5*(row==1),row) for row in range(3)
                           for h in range(41-(row==1))])
            assert len(dots) == n
            for k,(u,vpos) in enumerate(dots):
                cx = left+1.05+u*2.305
                cy = y+(vpos-1)*2.09
                disk(cx,cy,.968,BLUE if k<count else PEACH)
            text(left+97.1,y,f'{count}/{n}',7.02,COBALT,bold=(i==0))


def test_rate(k, db):
    field = ('source_rows', 'target_rows')[db]
    return 100*float(support[f'value_t{k}'][field])/float(support[f'rate_t{k}'][field])


def panel_d():
    """Observed retesting frequencies. No extrapolation beyond the decision times."""
    title(.35,228.9,'d','Repeat testing before adjustment')
    x = lambda k: 32+69.1*k
    y = lambda v: 335.2 - (v-50)*1.91
    for db, (col, dark) in enumerate(((BLUE,COBALT),(VIOLET,PURPLE))):
        xx = (22.5,107)[db]
        line(xx,241.9,xx+13,241.9,col,1.1)
        marker(xx+6.5,241.9,dark,db,1.88,db,.9)
        text(xx+17,241.9,COHORTS[db],7.16,INK)
    for v in range(50,91,10):
        text(18.7,y(v),str(v)+'%',6.96,TEXT,'r')
        line(22,y(v),181,y(v),GRID,.51)
    line(22,341,181,341,AXIS,.52)
    for k in range(3):
        mid(x(k),349.5,f'{6*(k+1)} h',7.4,INK)
    curves = [[(x(k),y(test_rate(k,db))) for k in range(3)] for db in (0,1)]
    path(curves[0]+curves[1][::-1],fill='#E4F0F8',opacity=.88)
    for k in range(3):
        line(x(k),curves[0][k][1],x(k),curves[1][k][1],'#8BAFCB',.67,[2.2,1.35])
    for db, (col, dark) in enumerate(((BLUE,COBALT),(VIOLET,PURPLE))):
        path(curves[db],col,1.58)
        for k, (xx,yy) in enumerate(curves[db]):
            marker(xx,yy,dark,db,2.00,db,1)
            # Lift only the 12 h MIMIC-IV label to clear
            # the incoming segment. Do not mask the line with a white halo.
            lifted = (db == 0 and k == 1)
            dy = -10.55 if lifted else (6.76 if db else -6.76)
            mid(xx,yy+dy,f'{test_rate(k,db):.1f}',7.5,dark,True,
                None if lifted else WHITE)
    for k in range(3):
        a, b = curves[0][k][1],curves[1][k][1]
        mid(x(k)+13.9*(k==0)-13.3*(k==2), .5*(a+b),f'{-raw_gap(k)*6:.1f} pp',6.85,TEXT,False,'#E4F0F8' if k==1 else None)


def panel_e():
    """Two simultaneous checks. Other borrowing requirements remain separate."""
    title(193,228.9,'e','Measurement equivalence and source support')
    left, right = 225, 483
    x = lambda v: left+(v+4.55)*(right-left)/5.86
    y = lambda v: 329.9-(v-12.5)*1.44
    for j,(label,col,dk) in enumerate([('Retesting',PEACH,BRICK),('Measured glucose',TEAL,SEA)]):
        xx = (223,300)[j]
        line(xx,241.9,xx+12,241.9,col,1.28)
        marker(xx+6,241.9,dk,not j,1.83,not j,.82)
        text(xx+16,241.9,label,7.18,INK)
    rect(397.5,238.45,10,7,'#CDEBE5')
    text(411,241.9,'Both criteria met',7.12,INK)
    rect(x(-1),y(66),x(1)-x(-1),y(25)-y(66),'#DFF4EE')
    rect(left,y(25),right-left,y(12.5)-y(25),'#FFF3E9')
    for v in (-4,-3,-2,-1,0,1):
        line(x(v),y(66),x(v),y(25),SEA if abs(v)==1 else GRID,
             .68 if abs(v)==1 else .47,[2.6,1.65] if abs(v)==1 else None)
        mid(x(v),336.6,tick(v),7.03,TEXT)
    for v in (25,40,50,60):
        line(left,y(v),right,y(v),BRICK if v==25 else GRID,
             .72 if v==25 else .42,[2.6,1.4] if v==25 else None)
        text(left-3.6,y(v),str(v),7.0,BRICK if v==25 else TEXT,'r')
    line(left,y(66),left,y(12.5),AXIS,.63)
    line(left,y(12.5),right,y(12.5),AXIS,.63)
    vertical(204.4,291,'Source ESS (%)',7.42,TEXT)
    mid((left+right)/2,349.5,'Standardized difference / equivalence margin',7.48,INK)
    for ch, col, dk in [('rate',PEACH,BRICK),('value',TEAL,SEA)]:
        points = []
        for k in range(3):
            key = f'{ch}_t{k}'
            v,lo,hi = gap(key)
            ess = 100*float(support[key]['source_weight_ess_fraction'])
            assert -4.55 < lo < hi < 1.31 and 12.5 < ess < 66
            points.append((x(v),y(ess),x(lo),x(hi)))
        path([(xx,yy) for xx,yy,_,_ in points],col,1.45)
        for k,(xx,yy,low,high) in enumerate(points):
            line(low,yy,high,yy,dk,1.01)
            for edge in (low,high):
                line(edge,yy-2,edge,yy+2,dk,.9)
            marker(xx,yy,dk,ch=='rate',2.1,ch=='rate',1.0)
            if ch=='rate':
                if k<2:
                    xx2 = (low+high)/2+5.7 if k==0 else (low+high)/2+1
                    text(xx2,yy-6.4,f'{(k+1)*6} h',7.16,dk,bold=True,halo=WHITE)
                    text(xx2+(15 if k==0 else 18.4),yy-6.4,
                         sign(gap(f'rate_t{k}')[0]*6)+' pp',7.13,INK,halo=WHITE)
                else:
                    text(low-36.5,yy,'18 h',7.16,dk,'r',True)
                    text(low-2.5,yy,sign(gap('rate_t2')[0]*6)+' pp',7.13,INK,'r')
            elif k < 2:
                text(high+3.5,yy-4.45,f'{(k+1)*6} h',7.15,dk,bold=True,halo='#DFF4EE')
            else:
                ess_value = 100*float(support['value_t2']['source_weight_ess_fraction'])
                text(low-3.6,yy-4.8,'18 h',7.1,dk,'r',True)
                text(x(1)-2.25,yy-5.25,f'{ess_value:.1f}% ESS',7.0,dk,'r',True,'#DFF4EE')
    last_ess = float(support['rate_t2']['source_weight_ess_fraction'])*100
    text(x(gap('rate_t2')[2])+4.8,y(last_ess),f'{last_ess:.1f}% ESS',7.1,BRICK,bold=True)


def gap(component):
    z = monitor[component]
    v, lo, hi, m = (float(z[f]) for f in (
        'estimate', 'componentwise_equivalence_lower',
        'componentwise_equivalence_upper', 'practical_margin'))
    assert float(z['componentwise_equivalence_coverage']) == .90
    assert m == (.06 if component.startswith('rate') else .15)
    assert (lo > -m and hi < m) == component.startswith('value')
    return v/m, lo/m, hi/m


def raw_gap(k):
    """Unstandardized retesting frequency from the eligible rows in Table 2."""
    denominators = support[f'rate_t{k}']
    numerators = support[f'value_t{k}']
    freq = {col: float(numerators[col])/float(denominators[col])
            for col in ('target_rows', 'source_rows')}
    return (freq['target_rows']-freq['source_rows'])/.06


def verify_labels():
    """Cross-check every verbal direction claim against the archived values."""
    assert all(risk(0, db, method) < 0 for db in (0, 1) for method in METHODS)
    assert all(risk(1, db) > 0 for db in (0, 1))
    for i, endpoint in enumerate(CODES):
        hs = hospitals[endpoint]
        values = [float(folds[endpoint,k]['risk_difference_per_1000']) for k in range(3)]
        assert abs(min(values) - 1000*float(hs['fold_contrast_minimum'])) < 1.e-8
        assert abs(max(values) - 1000*float(hs['fold_contrast_maximum'])) < 1.e-8
        assert all(v < 0 for v in values) if i == 0 else min(values) < 0 < max(values)
    components = rows('Table_8_clinical_components')
    assert len(components) == 6
    for row in components:
        for key in ('estimate', 'ci_lower', 'ci_upper'):
            reference = float(row[key+'_per_1000'])
            val = risk(OUTCOMES.index(row['Outcome']), COHORTS.index(row['Database']), field=key)
            assert abs(reference-val) < 1.e-8
    for k in range(3):
        est, lo, hi = gap('rate_t'+str(k))
        assert raw_gap(k) < est and hi < -1
        assert abs(gap('value_t'+str(k))[0]) < 1
        for ch in CHANNELS:
            record = support[f'{ch}_t{k}']
            assert int(record['state_time']) == k
            assert float(record['target_history_overlap_fraction']) > .94
            assert float(record['source_probability_clip_fraction']) <= .01
            assert float(record['maximum_weighted_absolute_smd']) <= .15
            assert (float(record['source_weight_ess_fraction']) < .25) == (
                ch == 'rate' and k == 2)


def main():
    global pdf
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('clinical.pdf'))
    output = parser.parse_args().out
    verify_labels()
    output.parent.mkdir(exist_ok=True, parents=True)
    pdf = canvas.Canvas(str(output), pagesize=(W, H), pageCompression=1,
                        invariant=1, initialFontName=FONT)
    pdf.setTitle('Insulin policy effects, hospital sensitivity and glucose monitoring')
    pdf.setAuthor('Anonymous Authors')
    pdf.setLineJoin(1)
    for plot in (panel_a, panel_b, panel_c, panel_d, panel_e):
        pdf.saveState()
        plot()
        pdf.restoreState()
    pdf.showPage()
    pdf.save()


if __name__ == '__main__':
    main()


