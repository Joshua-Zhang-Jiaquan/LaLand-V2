"""Verified end-of-cycle comparisons for three context conditions and five readers."""
from csv import writer
from io import StringIO
from pathlib import Path

from ordinary_backoff import check, read
from ordinary_backoff.table import validate as ordinary
from calibrated_cache.table import verify as calibration
from shared_calibration.table import verify as shared
from archive_calibration.table import verify as opening
from lookup_effect.table import validate as contrast

HERE = Path(__file__).resolve().parent
PINS = {
    "ordinary_backoff":"e9157f750b73beb7f5d9ef2ec55fd094433dba87ebd23ea12918431d61057db3",
    "calibrated_cache":"f2f49014a4770d95ebe93e77769615b147dc41bf91c1f8d18573968eb5add947",
    "lookup_effect":"dc26ffa85251bf7dc3d6815f623906605458964b70035e583c2691b013b25dd8",
    "archive_calibration":"cb3ee225a275df0bdd34c63510c8503d510776598cdd823d7b0637acc35364ff",
    "distant_opening":"51596cde3d9aabcdca4949e932d551add5e92703e76be7152312a27402a967d6",
    "shared_calibration":"d147a3989b258771b39fa3af5e4903b2ccd6fdd23d106088fb0883e166180861",
}
READERS = ("F1","F2","H1","H2","Qwen")
DOMAINS = {"mean":"All domains","english":"English","chinese":"Chinese","math":"Math","qa":"QA"}


def path(k):
    return HERE.parent/k/"result.json"


def evidence():
    def raw(k):
        return read(path(k),PINS[k])
    a = ordinary(raw("ordinary_backoff"))
    c = calibration(raw("calibrated_cache"))
    change = contrast(raw("lookup_effect"))
    far = opening(path("archive_calibration"),PINS["archive_calibration"])
    recent = raw("distant_opening")
    q = shared(path("shared_calibration"),PINS["shared_calibration"])
    check(a["terms"]==c["terms"] and all(z["step"]==11778 and z["seed"]==42
              for z in (a,c,far,q)) and c["parent"]==PINS["ordinary_backoff"] and
          c["targets"]==61440 and c["pairs"]==120 and far["pairs"]==20 and
          far["minimum_lag"]>262144 and q["documents"]==16 and recent["pairs"]==20,
          "mismatched development panels")
    check(not far["decision"]["extra_history"] and c["decision"]["extra_history"]
          and q["decision"]["positive"]==list(READERS[:4]) and
          q["decision"]["unresolved"]==["Qwen"],"update the accompanying text")
    return a,c,change,far,recent,q


def level_list(data,domain="mean"):
    a,c = data[:2]
    def value(row):
        return row["mean"] if domain=="mean" else row["by_domain"][domain]
    return [(label,value(z["levels"][k])) for label,z,k in (
        ("Full neural 16K",a,"native16"),("Original sparse 16K",c,"intact"),
        ("Calibrated 4K",c,"calibrated4"),("Swapped opening",c,"calibrated_exchange"),
        ("Calibrated 16K",c,"calibrated16"))]


def estimates(data):
    _,c,x,f,t,q = data
    for name,k in (("Original sparse 16K","calibration"),("Short 4K lookup","history"),
                   ("Swapped opening","opening")):
        yield "ordinary",name,c["contrasts"][k],"nats/target",120
    for name,k in (("Short lookup","crop C minus A"),("Swapped opening","swap C minus A"),
                   ("Constant rates","intact F minus C")):
        yield "interaction" if k!="intact F minus C" else "rate",name,x["effects"][k],"nats/target",120
    for name,k in (("Recent history","recent"),("Swapped opening","exchange")):
        yield "packed",name,f["contrasts"][k],"nats/target",20
    for name,k in (("Recent history","recent_minus_remote"),("Swapped opening","swapped_minus_remote")):
        yield "tails",name,t["effects"][k],"nats/target",20
    for k in READERS:
        yield "shared","Qwen3.5-4B" if k=="Qwen" else k,q["readers"][k]["gain"],"bits/byte",16


def csv_text(data):
    out = StringIO()
    w = writer(out,lineterminator="\n")
    w.writerow(["panel","contrast_or_reader","units","gain","joint_95_low","joint_95_high",
                "positive","total_units","trimmed_if_available"])
    for panel,name,item,unit,n in estimates(data):
        wins = item["better"] if "better" in item else item["positive"]
        w.writerow([panel,name,unit,item["mean"],*item["band95"],wins,n,item.get("trimmed","")])
    return out.getvalue()
