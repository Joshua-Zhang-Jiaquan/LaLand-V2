"""Register the training-only selection order and the retained alternate forecasts."""
from . import combine as c

EARLY=("native","edit","complete","cache","shared","context_alternative","contextual")


def selected(loss):
    if set(loss)!=set(c.ORDER):raise ValueError("incomplete predictors")
    def best(options):return min(options,key=lambda k:loss[k])
    constant=tuple(k for k in c.ORDER if k.split(".")[-1] in c.STATIC)
    revise=tuple(k for k in c.ORDER if k.split(".")[-1] in c.ADAPTIVE)
    chosen=best(c.ORDER)
    adaptive=best(revise)
    use=adaptive if chosen=="contextual" else chosen
    result=dict(candidate=chosen,constant=best(constant),adaptive=adaptive,
                reader=use.rsplit(".",1)[0],alternate=adaptive.rsplit(".",1)[0])
    for arm in c.ARMS:result[arm]=best(k for k in revise if k.startswith(arm+"."))
    return result


def controls(picks):
    adaptive=picks["adaptive"]
    fixed=tuple(k+"."+z for k in (picks["reader"],picks["alternate"]) for z in c.STATIC)
    same=tuple(picks["alternate"]+"."+s+adaptive[-1] for s in c.STATES)
    names=tuple(dict.fromkeys((*EARLY,*(r+".sparse" for r in c.READS),*fixed,
                      picks["candidate"],picks["constant"],adaptive,*(picks[a] for a in c.ARMS),*same)))
    pairs={}
    seen=set()
    def compare(k,q):
        key=frozenset((k,q))
        if len(key)>1 and key not in seen:
            seen.add(key)
            pairs[k+" vs "+q]=(k,q)
    for q in names:compare(picks["candidate"],q)
    for q in (*c.STATIC,"sparse"):compare(adaptive,picks["alternate"]+"."+q)
    compare(adaptive,"contextual")
    for a in c.ARMS:compare(a+".final.sparse",a+".initial.sparse")
    return names,pairs
