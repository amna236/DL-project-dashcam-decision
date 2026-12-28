"""Join the two labels of every round 4 segment.

    python src/labels_round4.py compare     # agreement between members, and a page for the clips where they differ
    (add 5 for round 5)
    python src/labels_round4.py final       # after the pairs settled those clips: the 100 final labels

compare needs data/labelling_round4/labels/labels4_<Member>.csv from all four members.
The settled clips come back as labels/settled4.csv. The system's output is not used here.
"""
import json
import shutil
import sys

import pandas as pd

from segments import MEMBERS, ROOT

ROUND = int(sys.argv[2]) if len(sys.argv) > 2 else 4
HOME = ROOT / "data" / f"labelling_round{ROUND}"
LABELS = HOME / "labels"
REPORTS = ROOT / "reports" / f"round{ROUND}"
ORDER = ["STOP", "SLOW DOWN", "MAINTAIN", "SPEED UP"]


def both():
    table = pd.read_csv(ROOT / "data" / "videos" / f"segments_round{ROUND}.csv")
    answers = pd.concat(pd.read_csv(LABELS / f"labels{ROUND}_{m}.csv", keep_default_na=False) for m in MEMBERS)
    wrong = answers[~answers.advisory.isin(ORDER)]
    if len(wrong) or len(answers) != 200:
        raise SystemExit(f"{len(answers)} of 200 labels, without a valid advisory: {wrong[['segment', 'member']].values.tolist()}")
    given = answers.set_index(["segment", "member"]).advisory
    table["first_label"] = [given[k] for k in zip(table.segment, table.member)]
    table["second_label"] = [given[k] for k in zip(table.segment, table.second)]
    return table


def compare():
    t = both()
    same = t.first_label == t.second_label
    share = [pd.concat([t.first_label, t.second_label]).eq(a).mean() for a in ORDER]
    chance = sum(p * p for p in share)
    REPORTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([["segments labelled by two members", len(t)], ["same label", same.sum()], ["agreement", round(same.mean(), 3)],
                  ["Scott's pi (agreement beyond chance)", round((same.mean() - chance) / (1 - chance), 3)]],
                 columns=["measure", "value"]).to_csv(REPORTS / "agreement.csv", index=False)
    print((REPORTS / "agreement.csv").read_text())
    print(pd.crosstab(t.first_label, t.second_label).reindex(index=ORDER, columns=ORDER, fill_value=0))
    differ = t[~same]
    folder = HOME / "settle"
    (folder / "clips").mkdir(parents=True, exist_ok=True)
    for s in differ.segment:
        shutil.copy(ROOT / "data" / "videos" / f"segments_round{ROUND}" / f"{s}.mp4", folder / "clips")
    page = (HOME / MEMBERS[0] / "label.html").read_text(encoding="utf-8")
    page = page.replace(f'"{MEMBERS[0]}"', '"Pair"').replace(f"Advisory labelling: {MEMBERS[0]}", "Clips to settle together")
    start = page.index("SEGMENTS = [") + len("SEGMENTS = ")
    page = page[:start] + json.dumps(differ.segment.tolist()) + page[page.index("]", start) + 1:]
    notes = {r.segment: f" | {r.member}: {r.first_label}, {r.second}: {r.second_label}" for r in differ.itertuples()}
    page = page.replace("(${s})`;", "(${s})${WHO[s]}`;").replace("let i = 0;", f"const WHO = {json.dumps(notes)};\nlet i = 0;")
    page = page.replace(f"`labels{ROUND}_${{MEMBER}}.csv`", f'"settled{ROUND}.csv"')
    (folder / "label.html").write_text(page, encoding="utf-8")
    shutil.make_archive(str(HOME / f"settle_round{ROUND}"), "zip", folder)
    print(f"{len(differ)} clips to settle: {HOME} settle_round{ROUND}.zip")


def final():
    t = both()
    same = t.first_label == t.second_label
    settled = pd.read_csv(LABELS / f"settled{ROUND}.csv", keep_default_na=False).set_index("segment").advisory if (~same).any() else {}
    t["advisory"] = [a if ok else settled[s] for a, ok, s in zip(t.first_label, same, t.segment)]
    assert t.advisory.isin(ORDER).all(), t[~t.advisory.isin(ORDER)].segment.tolist()
    t.assign(note="")[["segment", "member", "advisory", "note"]].to_csv(LABELS / f"final{ROUND}.csv", index=False)
    print(t.advisory.value_counts().to_string())


if __name__ == "__main__":
    {"compare": compare, "final": final}[sys.argv[1]]()
