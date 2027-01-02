"""A standalone overview. All coordinates refer to the printed view box."""
from html import escape
from . import READERS, estimates, level_list

DARK = "#142d40"
INK = "#1a3549"
MUTED = "#4b6270"
GREEN = "#086b62"
GOLD = "#9f5516"
LIGHT = "#e2e9eb"


def figure(data):
    _,c,_,_,_,q = data
    series = list(estimates(data))
    levels = level_list(data)
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 1530" '
           'width="1140" height="1530" role="img" aria-labelledby="title desc">',
           '<title id="title">LaLand V2 development results for calibrated history lookup</title>',
           '<desc id="desc">Calibrated lookup lowers 16K loss. Both comparisons at 524K '
           'have intervals crossing zero. Qwen3.5-4B leads on the shared text.</desc>']
    add = out.append

    def rect(x,y,w,h,color):
        add(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{color}"/>')

    def text(x,y,s,size=19,ink=INK,bold=False):
        weight = "bold" if bold else "normal"
        add(f'<text x="{x}" y="{y}" font-family="Helvetica,Arial,sans-serif" '
            f'font-size="{size}" font-weight="{weight}" fill="{ink}">{escape(s)}</text>')

    def section(y,name,context):
        text(56,y,name,28,DARK,True)
        text(56,y+32,context,18,MUTED)

    def forest(y,items,lo,hi):
        def at(x):
            return 328+(x-lo)/(hi-lo)*352
        text(56,y,"CONTROL",15,MUTED,True)
        text(328,y,"GAIN IN NATS PER TARGET",15,MUTED,True)
        text(715,y,"MEAN  [ JOINT 95% ]",15,MUTED,True)
        text(1013,y,"WINS",15,MUTED,True)
        rect(56,y+12,1028,1,LIGHT)
        for j,(_,name,s,_,n) in enumerate(items):
            base = y+42+41*j
            l,r = s["band95"]
            ink = GREEN if l>0 else GOLD
            text(56,base,name,19)
            rect(328,base-7,352,1,LIGHT)
            rect(at(l),base-9,at(r)-at(l),5,ink)
            rect(at(l),base-13,2,13,ink)
            rect(at(r),base-13,2,13,ink)
            add(f'<circle cx="{at(s["mean"]):.2f}" cy="{base-6.5}" r="7" fill="{ink}"/>')
            text(715,base,f"{s['mean']:+.4f}  [{l:+.4f}, {r:+.4f}]",18,ink,True)
            wins = s["positive"] if "positive" in s else s["better"]
            text(1013,base,f"{wins}/{n}",18)
        rect(at(0),y+16,1,len(items)*41+2,MUTED)
        text(326,y+len(items)*41+40,f"{lo:.2f}",15,MUTED)
        text(int(at(0))-4,y+len(items)*41+40,"0",15,MUTED)
        text(635,y+len(items)*41+40,f"+{hi:.2f}",15,MUTED)

    rect(0,0,1140,1530,"#ffffff")
    rect(0,0,1140,190,DARK)
    rect(56,33,32,5,"#71d3ba")
    text(102,42,"LALAND V2     /     DEVELOPMENT     /     1 JAN 2027",17,"#a8e5d6",True)
    text(56,105,"When does a longer lookup help?",47,"#ffffff",True)
    text(56,152,"F2   /   200M parameters   /   10B training positions   /   step 11,778   /   seed 42",
         21,"#cde2eb")
    section(242,"01    The sparse reader benefits from 16K history",
            "240 documents across four domains. Only the lookup sees more than 3,840 prompt tokens.")
    rect(56,301,1028,101,"#e8f5f1")
    for k,(name,value) in enumerate((levels[1],levels[2],levels[4])):
        text(81+337*k,334,name,18,MUTED)
        text(81+337*k,380,f"{value:.4f}",36,GREEN if k==2 else INK,True)
    text(56,439,"Lower loss is better. Positive differences below favor calibrated 16K. Wins count pairs.",18)
    forest(482,series[:3],-.02,.11)
    part = c["views"]["intact"]["contributions"]
    direct = part["adaptive_supported"]["mean"]
    rest = part["adaptive_unsupported"]["mean"]
    text(56,687,f"Against the original reader, targets with a direct vote contributed {direct:+.4f} nats per target.",19,INK,True)
    text(56,716,f"Remaining targets contributed {rest:+.4f}. Both contributions use all 61,440 targets as the denominator.",18,MUTED)
    rect(56,747,1028,2,LIGHT)

    section(799,"02    The gain beyond 262K is uncertain",
            "40 packed histories at 524K. The opening changes at least 265,969 tokens before each prediction.")
    forest(880,series[6:8],-.17,.35)
    text(56,1038,"Both intervals cross zero. Removing the three strongest wins reverses both means.",19,GOLD,True)
    text(56,1068,"The sparse lookup changes here. The neural reader still uses the same 4K input.",18,MUTED)
    rect(56,1095,1028,2,LIGHT)

    section(1147,"03    Qwen3.5-4B retains a large lead",
            "16 shared 4K texts, scored with calibrated lookup. Lower bits per UTF-8 target byte is better.")
    for i,k in enumerate(READERS):
        value = q["readers"][k]["levels"]["calibrated"]["mean"]
        y = 1222+i*37
        ink = GREEN if k=="Qwen" else INK
        text(56,y,"Qwen3.5-4B" if k=="Qwen" else k,19,ink,True)
        rect(254,y-14,669,15,LIGHT)
        rect(254,y-14,669*value/1.25,15,ink)
        text(962,y,f"{value:.6f}",19,ink,True)
    text(56,1422,"Calibration improved all four LaLand models over their original sparse predictions on these texts.",18)
    rect(0,1459,1140,71,DARK)
    text(56,1502,"Separate development panels  /  10,000 bootstrap draws per study  /  No held-out claims",18,"#dcecf2")
    return "\n".join(out+["</svg>",""])
