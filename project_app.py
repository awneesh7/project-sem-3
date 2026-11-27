"""Train Journey Time Prediction System - standalone project app (Level 6 + extras).

Self-contained: needs only this file + Dataset1.csv in the same folder.
Run:  streamlit run project_app.py
"""
from datetime import time as dtime
from pathlib import Path
import io
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

DATA = Path(__file__).resolve().parent / "Dataset1.csv"
TARGET = "Journey_Duration_Min"
MODELS = {  # name -> features
    "Improved Linear Regression (distance + stops)": ["Total_Distance", "Total_Stops"],
    "Basic Linear Regression (distance only)": ["Total_Distance"],
    "Extra: Random Forest (distance + stops + departure hour)": ["Total_Distance", "Total_Stops", "Departure_Hour"],
}

# ------------------------------------------------------------------ data + models
def build_journeys(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean raw station rows and return one row per train (same logic as Levels 1-2)."""
    df = raw.copy(); df.columns = [c.strip() for c in df.columns]
    df = df.drop_duplicates().drop_duplicates(["Train_No", "SN"])
    df = df[df["Distance"] >= 0].sort_values(["Train_No", "SN"], kind="stable").reset_index(drop=True)
    a = pd.to_timedelta(df["Arrival_time"]).dt.total_seconds().values / 60
    d = pd.to_timedelta(df["Departure_Time"]).dt.total_seconds().values / 60
    tid = df["Train_No"].values
    first = np.r_[True, tid[1:] != tid[:-1]]; last = np.r_[tid[1:] != tid[:-1], True]
    arr = np.where(first, d, a)                       # origin: 00:00:00 arrival is a placeholder
    dep = np.where(last & (d == 0), arr, d)           # terminus: 00:00:00 departure is a placeholder
    seq = np.column_stack([arr, dep]).ravel(); t2 = np.repeat(tid, 2)
    step = np.diff(seq, prepend=seq[0]); step[step < 0] += 1440     # crossed midnight
    step[np.r_[True, t2[1:] != t2[:-1]]] = 0
    cum = pd.Series(step).groupby(t2).cumsum().values
    df["Cum"], df["Dep"] = cum[0::2], dep   # arrival clock of each station
    g = df.groupby("Train_No")
    j = pd.DataFrame({"Start_Station": g["Station_Name"].first(), "End_Station": g["Station_Name"].last(),
                      "Departure_Min": g["Dep"].first(),
                      "Total_Distance": g["Distance"].last() - g["Distance"].first(),
                      "Total_Stops": g.size(), TARGET: g["Cum"].last()}).reset_index()
    j["Departure_Hour"] = (j["Departure_Min"] // 60).astype(int)
    speed = j["Total_Distance"] / (j[TARGET] / 60)
    return j[(j["Total_Distance"] > 0) & speed.between(3, 100)].reset_index(drop=True)

@st.cache_resource(show_spinner="Loading data and training models...")
def load_system(csv_bytes=None):
    raw = pd.read_csv(io.BytesIO(csv_bytes)) if csv_bytes else pd.read_csv(DATA)
    j = build_journeys(raw)
    tr, te = train_test_split(j.index, test_size=0.2, random_state=42)
    j["Split"] = "Train"; j.loc[te, "Split"] = "Test (unseen)"
    models, metrics = {}, []
    for name, feats in MODELS.items():
        m = RandomForestRegressor(150, min_samples_leaf=2, n_jobs=-1, random_state=42) if "Forest" in name else LinearRegression()
        m.fit(j.loc[tr, feats], j.loc[tr, TARGET]); p = m.predict(j.loc[te, feats])
        y = j.loc[te, TARGET]; models[name] = m
        metrics.append({"Model": name, "MAE (min)": mean_absolute_error(y, p),
                        "RMSE (min)": mean_squared_error(y, p) ** .5, "R2": r2_score(y, p)})
    return j, te, models, pd.DataFrame(metrics).set_index("Model")

def predict(models, name, dist, stops, hour):
    X = pd.DataFrame({"Total_Distance": np.atleast_1d(dist), "Total_Stops": stops, "Departure_Hour": hour})
    return np.maximum(models[name].predict(X[MODELS[name]]), 1.0)

def fmt(m):
    m = int(round(m)); d, r = divmod(m, 1440); h, mm = divmod(r, 60)
    return (f"{d}d " if d else "") + f"{h}h {mm:02d}m"

def arrival(dep: dtime, m):
    tot = dep.hour * 60 + dep.minute + int(round(m)); day = tot // 1440
    return f"{tot % 1440 // 60:02d}:{tot % 60:02d}" + (f"  (+{day} day{'s' if day > 1 else ''})" if day else "")

# ------------------------------------------------------------------ charts (all react to inputs)
def chart_distance(j, models, name, stops, hour, dist, pred, mae, actual, zoom):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    xmax = max(dist * 1.6, 150) if zoom else j["Total_Distance"].max()
    sub = j[j["Total_Distance"] <= xmax].sample(min(2500, (j["Total_Distance"] <= xmax).sum()), random_state=1)
    ax.scatter(sub["Total_Distance"], sub[TARGET], s=7, alpha=.25, color="grey", label="Real trains")
    xs = np.linspace(1, xmax, 200); ys = predict(models, name, xs, stops, hour)
    ax.plot(xs, ys, color="#2a6fdb", lw=2, label=f"Model line ({stops} stops)")
    ax.fill_between(xs, ys - mae, ys + mae, color="#2a6fdb", alpha=.15, label=f"±{mae:.0f} min typical error")
    ax.scatter(dist, pred, s=220, marker="*", color="gold", edgecolor="black", zorder=5, label="Your prediction")
    if actual is not None:
        ax.scatter(dist, actual, s=90, color="crimson", edgecolor="black", zorder=5, label="Actual duration")
    ax.set(xlim=(0, xmax), ylim=(0, max(ys.max(), pred) * 1.15), xlabel="Distance (km)",
           ylabel="Journey duration (min)", title="Distance vs duration"); ax.legend(fontsize=8)
    fig.tight_layout(); return fig

def chart_pred_actual(j, te, models, name, pred, mae, actual):
    fig, ax = plt.subplots(figsize=(7, 4.6)); t = j.loc[te]
    p = predict(models, name, t["Total_Distance"].values, t["Total_Stops"].values, t["Departure_Hour"].values)
    ax.scatter(t[TARGET], p, s=7, alpha=.3, color="#2a6fdb", label="Unseen test trains")
    lim = [0, 4500]; ax.plot(lim, lim, "r--", label="Perfect prediction")
    ax.axhline(pred, color="gold", lw=2, label="Your predicted value")
    ax.axhspan(pred - mae, pred + mae, color="gold", alpha=.2)
    if actual is not None:
        ax.scatter(actual, pred, s=220, marker="*", color="gold", edgecolor="black", zorder=5, label="Your journey (actual vs predicted)")
    ax.set(xlim=lim, ylim=(-100, 4500), xlabel="Actual duration (min)", ylabel="Predicted duration (min)",
           title="Predicted vs actual"); ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); return fig

def chart_stops(models, name, dist, hour, stops, pred):
    fig, ax = plt.subplots(figsize=(7, 4.6)); s = np.arange(2, 81)
    ys = [predict(models, name, dist, k, hour)[0] for k in s]
    ax.plot(s, ys, color="#e07b00", lw=2, label=f"Prediction for {dist} km")
    ax.scatter(stops, pred, s=220, marker="*", color="gold", edgecolor="black", zorder=5, label="Your selection")
    ax.set(xlabel="Number of stops", ylabel="Predicted duration (min)", title="What-if: effect of number of stops"); ax.legend()
    fig.tight_layout(); return fig

# ------------------------------------------------------------------ app
def main():
    st.set_page_config(page_title="Train Journey Predictor", page_icon="🚆", layout="wide")
    st.markdown("""<style>
      .block-container{padding-top:1.2rem;max-width:1250px}
      [data-testid=stMetricValue]{font-size:clamp(1.3rem,4vw,2rem)}
      @media(max-width:640px){.block-container{padding:.8rem .6rem} h1{font-size:1.45rem!important}}
    </style>""", unsafe_allow_html=True)
    st.title("🚆 Train Journey Time Prediction System")

    csv_bytes = None
    if not DATA.exists():
        up = st.file_uploader("Dataset1.csv not found next to this file - upload it", type="csv")
        if up is None: st.stop()
        csv_bytes = up.getvalue()
    j, te, models, metrics = load_system(csv_bytes)

    for k, v in dict(dist=500, stops=15, dep=dtime(12, 0), known=False, actual=600, history=[]).items():
        st.session_state.setdefault(k, v)

    # ---------- inputs
    with st.expander("⚡ Quick fill from a real train (optional)"):
        labels = j["Train_No"].astype(str) + " | " + j["Start_Station"] + " → " + j["End_Station"] + " | " + j["Split"]
        pick = st.selectbox("Search a train number or station", labels, index=None, placeholder="e.g. 12951 or MUMBAI")
        def load_train():
            r = j.loc[labels[labels == st.session_state.pick].index[0]]
            st.session_state.update(dist=int(r.Total_Distance), stops=int(r.Total_Stops),
                dep=dtime(int(r.Departure_Min // 60), int(r.Departure_Min % 60)),
                known=True, actual=int(r[TARGET]))
        st.session_state["pick"] = pick
        st.button("Load this train's details + actual duration", on_click=load_train, disabled=pick is None)

    c1, c2 = st.columns(2)
    with c1:
        dist = st.slider("Total distance (km)", 1, 4500, key="dist")
        stops = st.slider("Total stops (incl. origin & destination)", 2, 120, key="stops")
    with c2:
        dep = st.time_input("Departure time", key="dep")
        name = st.selectbox("Prediction model", list(MODELS), key="model")
        known = st.checkbox("I know the actual duration (compare predicted vs actual)", key="known")
        actual = st.number_input("Actual duration (minutes)", 1, 12000, key="actual") if known else None

    pred = float(predict(models, name, dist, stops, dep.hour)[0]); mae = metrics.loc[name, "MAE (min)"]
    speed = dist / (pred / 60)

    # ---------- results
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted duration", fmt(pred)); m2.metric("Expected arrival", arrival(dep, pred))
    m3.metric("Average speed", f"{speed:.0f} km/h"); m4.metric("Likely range", f"{fmt(max(pred - mae, 1))} – {fmt(pred + mae)}")
    if actual is not None:
        err = pred - actual
        st.info(f"Actual {fmt(actual)} vs predicted {fmt(pred)} → error {err:+.0f} min ({abs(err) / actual * 100:.1f}%).")
    if not 15 <= speed <= 90:
        st.warning("These inputs imply an unusual average speed - treat the prediction with caution.")

    # ---------- live charts
    t1, t2, t3, t4, t5, t6 = st.tabs(["📈 Distance chart", "🎯 Predicted vs actual", "🔀 Stops what-if",
                                       "🧮 Scenarios & history", "📂 Batch predict", "📊 Model report"])
    with t1:
        zoom = st.toggle("Auto-zoom around my journey", True)
        st.pyplot(chart_distance(j, models, name, stops, dep.hour, dist, pred, mae, actual, zoom), use_container_width=True)
    with t2:
        st.pyplot(chart_pred_actual(j, te, models, name, pred, mae, actual), use_container_width=True)
        if actual is None: st.caption("Tick 'I know the actual duration' to place your own star on this chart.")
    with t3:
        st.pyplot(chart_stops(models, name, dist, dep.hour, stops, pred), use_container_width=True)
    with t4:
        sc = pd.DataFrame([("Your input", dist, stops), ("10% shorter distance", round(dist * .9), stops),
                           ("10% longer distance", round(dist * 1.1), stops), ("5 fewer stops (faster/express)", dist, max(2, stops - 5)),
                           ("5 more stops", dist, stops + 5)], columns=["Scenario", "Distance (km)", "Stops"])
        sc["Predicted"] = [fmt(predict(models, name, d, s, dep.hour)[0]) for d, s in zip(sc["Distance (km)"], sc["Stops"])]
        sc["Minutes"] = [round(predict(models, name, d, s, dep.hour)[0]) for d, s in zip(sc["Distance (km)"], sc["Stops"])]
        st.dataframe(sc, hide_index=True, use_container_width=True)
        if st.button("💾 Save this prediction to history"):
            st.session_state.history.append({"Distance_km": dist, "Stops": stops, "Departure": dep.strftime("%H:%M"),
                "Model": name, "Predicted_min": round(pred), "Actual_min": actual})
        if st.session_state.history:
            h = pd.DataFrame(st.session_state.history); st.dataframe(h, use_container_width=True)
            st.download_button("Download history (CSV)", h.to_csv(index=False), "prediction_history.csv", "text/csv")
            st.button("Clear history", on_click=lambda: st.session_state.history.clear())
    with t5:
        st.write("Upload a CSV with columns **Total_Distance** and **Total_Stops** (optional: **Departure_Hour**).")
        st.download_button("Download template", "Total_Distance,Total_Stops,Departure_Hour\n500,15,12\n1200,22,18\n", "template.csv")
        up = st.file_uploader("Your CSV", type="csv", key="batch")
        if up is not None:
            b = pd.read_csv(up)
            if not {"Total_Distance", "Total_Stops"} <= set(b.columns):
                st.error("Missing required columns.")
            else:
                if "Departure_Hour" not in b: b["Departure_Hour"] = 12
                b["Predicted_Min"] = np.maximum(models[name].predict(b[MODELS[name]]), 1).round()
                b["Predicted"] = b["Predicted_Min"].map(fmt)
                st.dataframe(b, use_container_width=True)
                st.download_button("Download predictions", b.to_csv(index=False), "predictions.csv")
    with t6:
        st.dataframe(metrics.round(3), use_container_width=True)
        st.caption("Evaluated on 20% unseen trains. Lower MAE/RMSE is better. Linear models are the ones required by the task; "
                   "Random Forest is an optional extra.")
        a, b = st.columns(2)
        a.metric("Trains used", f"{len(j):,}"); b.metric("Test trains", f"{len(te):,}")
        lin = models[list(MODELS)[0]]
        st.write(f"**Improved linear model:** duration ≈ {lin.intercept_:.1f} + {lin.coef_[0]:.3f} × distance + {lin.coef_[1]:.2f} × stops")

if __name__ == "__main__":
    main()
