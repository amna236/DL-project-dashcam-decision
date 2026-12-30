"""Web app: pick or upload a dashcam clip, watch it with live driving advice, and see how the system works and scores.

    streamlit run app/app.py
"""
import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

import clips
import panels

APP = Path(__file__).resolve().parent
REPORTS = APP.parent / "reports"
STATE = st.session_state

st.set_page_config(page_title="Dashcam driving advisory", page_icon=str(APP / "static" / "mark.svg"), layout="wide")
st.html(APP / "ui" / "page.css")
st.logo(str(APP / "static" / "mark.svg"), size="large")


def media_url(file, name):
    """Serve a video through Streamlit's own media store, so the browser can seek in it."""
    from streamlit.runtime import get_instance
    return get_instance().media_file_mgr.add(str(file), "video/mp4", name).lstrip("/")     # relative, because a web server can host the app under a sub-path


def heading(title, text):
    st.title(title, anchor=False)
    st.markdown(text)


# ------------------------------------------------------------------ page 1
def review():
    results = STATE.setdefault("results", {})
    found = clips.library()

    with st.sidebar:
        library = st.container()
        if clips.GPU:
            seconds = st.slider("Seconds to analyse", 5, 40, 20)
        else:
            seconds = st.slider("Seconds to analyse in your own clip", 5, 10, 5)
        up = st.file_uploader("Add your own clip", type=["mp4", "mov", "avi", "mkv"])
        if up and STATE.get("upload_id") != up.file_id:
            file = Path(tempfile.mkdtemp()) / ("upload" + Path(up.name).suffix.lower())
            file.write_bytes(up.getbuffer())
            STATE.upload_id, STATE.upload, STATE.clip = up.file_id, {"name": up.name, "file": file, "light": "Yours"}, up.file_id
        if up:
            found = {STATE.upload_id: STATE.upload, **found}
        if not found:
            st.info("There are no clips in app/samples. Add your own clip above.")
            return
        if STATE.get("clip") not in found:
            STATE.clip = next(iter(found))

    def stored(name):
        return None if clips.GPU or found[name]["light"] == "Yours" else clips.saved(name)

    def pick():
        STATE.clip = STATE.library.pick or STATE.clip

    with library:
        panels.library(key="library", on_pick_change=pick, data={"selected": STATE.clip, "clips": [
            {"id": k, "name": c["name"], "light": c["light"], "poster": clips.poster(c["file"]), "done": (k, seconds) in results or stored(k) is not None}
            for k, c in found.items()]})

    clip, key = found[STATE.clip], (STATE.clip, seconds)
    done = results.get(key) or stored(STATE.clip)
    heading(clip["name"], "Play the clip, drag the timeline or choose a change of advice to jump to it." if done else
            "Choose a clip in the sidebar, then run the analysis.")
    slot = st.empty()

    data = {"token": f"{key}{bool(done)}", "name": clip["name"], "seconds": seconds, "analysed": bool(done),
            "wait": f"Takes about {round(seconds * 1.4)} seconds on the laptop GPU." if clips.GPU else
                    "This website has no GPU, so it can take a few minutes. If someone else is analysing a clip, yours starts after it.",
            "note": "Computed earlier on our laptop GPU, not on this website. " if stored(STATE.clip) else ""}
    try:
        shown = done["clip"] if done else clip["file"] if clip["light"] != "Yours" else clips.trim(clip["file"], seconds)
    except Exception:
        st.error("This video could not be read. Try an mp4 file.")
        return
    data["url"] = media_url(shown, "player")
    if done:
        data |= done["panel"]
    event = panels.player(key="player", data=data, on_analyse_change=lambda: None)

    if event.analyse and not done:
        bar = slot.progress(0.0, text="Preparing the clip and the models")
        results[key] = clips.analyse(clip["file"], seconds, lambda i, n: bar.progress(min(i / max(n, 1), 1.0), text=f"Reading frame {i} of {n}"))
        st.rerun()

    if done:
        a, b, _ = st.columns([1, 1, 2])
        a.download_button("Download annotated video", done["annotated"].read_bytes(), "annotated.mp4", "video/mp4", width="stretch")
        b.download_button("Download frame log (CSV)", done["table"].to_csv(index=False), "advisories.csv", "text/csv", width="stretch")


# ------------------------------------------------------------------ page 2
def pipeline():
    heading("How it works", "Follow one real frame through the six steps that run on every frame of a video.")
    data = json.loads((APP / "static" / "walkthrough.json").read_text())
    light = pd.read_csv(REPORTS / "w4_light_color.csv").query("split == 'test'").set_index("method").accuracy_lit_14px
    panels.pipeline(key="pipeline", data=data | {"image": "app/static/walkthrough.jpg", "lightCnn": f"{light['CNN']:.0%}", "lightRule": f"{light['HSV rule']:.0%}"})
    st.markdown("**Limits.** This is a simulation that gives advice only. It can miss small or poorly lit objects, and it is more "
                "cautious than a person: it often says SLOW DOWN where people said MAINTAIN or SPEED UP. " + ("Videos are processed on this computer." if clips.GPU else
                "Uploaded videos are processed on the web server and stay there until the app restarts, so do not upload private videos."))


# ------------------------------------------------------------------ page 3
def evaluation():
    det = pd.read_csv(REPORTS / "w4_detector_comparison.csv").set_index(["condition", "class"])
    rounds = pd.read_csv(REPORTS / "rules_all_rounds.csv").set_index("group")
    final = rounds.accuracy["all rounds"]
    speed = pd.read_csv(REPORTS / "round2" / "w4_advisory_summary.csv").set_index("group").accuracy
    confusion = pd.read_csv(REPORTS / "rules_all_rounds_confusion.csv").set_index("label").loc[clips.ORDER, clips.ORDER]
    base, tuned, gain = det.loc[("all", "all"), ["mAP50 COCO", "mAP50 fine-tuned", "mAP50 gain (points)"]]
    fps, slow = speed["system speed (FPS, mean)"], speed["system speed (FPS, slowest 5% of frames)"]

    heading("Results", "The detector and the average speed passed their targets. The advice did not reach 80%. "
            "The rules were frozen, then tested four times on new videos, 400 clips in all.")
    goal = lambda name, note, value, target, top, text, target_text: {
        "name": name, "note": note, "value": value, "target": target, "max": top, "text": text, "targetText": target_text, "met": bool(value >= target)}
    panels.results(key="results_panel", data={
        "goals": [goal("Better detection", f"mAP50 rose from {base:.3f} to {tuned:.3f}", gain, 10, 25, f"+{gain:.1f}", "+10 points"),
                  goal("Correct advice", "Agreement with 400 labelled segments from new videos", final * 100, 80, 100, f"{final:.1%}", "80%"),
                  goal("Real-time speed", f"Average FPS. The slowest 5% of frames ran at {slow:.1f}", fps, 15, 35, f"{fps:.1f} FPS", "15 FPS")],
        "classes": ["all", "person", "car", "truck", "traffic light"],
        "detector": {c: {k: [float(v) for v in det.loc[(c, k), ["mAP50 COCO", "mAP50 fine-tuned"]]] for k in ("all", "person", "car", "truck", "traffic light")}
                     for c in ("all", "daytime", "night")},
        "confusion": confusion.to_numpy().tolist(), "final": f"{final:.1%}",
        "rounds": [f"{rounds.accuracy[f'round {n}']:.0%}" for n in (2, 3, 4, 5)], "simple": f"{rounds['stopped-or-moving check']['all rounds']:.0%}"})

    st.subheader("Full tables", anchor=False)
    tables = {"Detector, per class": "w4_detector_comparison.csv", "Object classifier": "w3_final_results.csv", "Traffic light colour": "w4_light_color.csv",
              "Advice, every round": "rules_all_rounds.csv", "Agreement between two members, round 4": "round4/agreement.csv",
              "All versions, round 3": "round3/w4_baselines.csv", "All versions, round 4": "round4/w4_baselines.csv", "All versions, round 5": "round5/w4_baselines.csv"}
    choice = st.selectbox("Table", list(tables), label_visibility="collapsed")
    if (REPORTS / tables[choice]).exists():
        st.dataframe(pd.read_csv(REPORTS / tables[choice]), hide_index=True, width="stretch")


page = st.navigation([st.Page(review, title="Review a clip", icon=":material/smart_display:", default=True),
                      st.Page(pipeline, title="How it works", icon=":material/account_tree:"),
                      st.Page(evaluation, title="Results", icon=":material/monitoring:")])
page.run()
st.caption("AI335L semester project by Amna Imran, Zoya Umar, Ahlam Amjad and Fatir Bin Irfan. Dashcam clips from BDD100K. Not for use while driving.")
