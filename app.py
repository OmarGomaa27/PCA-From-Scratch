"""Interactive demo for "PCA from Scratch: What Drives Variation in Real Data?"

Every quantity on this page is produced by the hand-written functions in
src/methods.py.  scikit-learn appears in one place only -- the verification
panel -- exactly as it does in src/run_real.py.

Run locally with:   streamlit run app.py
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from load_data import load_wine                                  # noqa: E402
from methods import (                                            # noqa: E402
    my_mean, my_centre, my_standardize, my_covariance, my_eigen, my_sort,
    my_explained_variance, my_choose_k, my_scores, my_align_signs,
)

st.set_page_config(page_title="PCA from Scratch", page_icon="chart", layout="wide")

CULTIVAR_COLOURS = {1: "#C8102E", 2: "#1E3A8A", 3: "#047857"}


# ----------------------------------------------------------------- compute
@st.cache_data
def get_data():
    Xdf, y = load_wine()
    return Xdf, y


@st.cache_data
def pca_all_steps(standardize):
    """Steps 1-8 with our own functions; mirrors src/run_real.py."""
    Xdf, _ = get_data()
    X = Xdf.to_numpy(dtype=float)

    xbar = my_mean(X)                                   # Step 1
    Xc = my_centre(X, xbar)                             # Step 2
    s = None
    if standardize:
        Xc, s = my_standardize(Xc)                      # Step 3
    C = my_covariance(Xc)                               # Step 4
    total = np.trace(C)                                 # kept before deflation
    lam, W, iters = my_eigen(C, k=C.shape[0])           # Step 5
    order = np.argsort(-lam)
    lam, W = my_sort(lam, W)                            # Step 6
    iters = iters[order]                                # same permutation
    r, rho = my_explained_variance(lam, total)          # Step 7
    T = my_scores(Xc, W[:, :2])                         # Step 8
    return dict(Xc=Xc, C=C, s=s, lam=lam, W=W, iters=iters,
                r=r, rho=rho, T=T, total=total)


@st.cache_data
def library_check():
    """The only scikit-learn in the app. Mirrors src/run_real.py section 2."""
    from sklearn.decomposition import PCA

    Xdf, _ = get_data()
    X = Xdf.to_numpy(dtype=float)
    p = X.shape[1]
    raw, std = pca_all_steps(False), pca_all_steps(True)

    rows = []

    def add(label, mine, ref):
        mine, ref = np.asarray(mine, float), np.asarray(ref, float)
        rows.append({
            "Comparison": label,
            "max |diff|": np.abs(mine - ref).max(),
            "relative": np.linalg.norm(mine - ref) / np.linalg.norm(ref),
        })

    lib = PCA(n_components=p).fit(X)                    # sklearn centres itself
    add("raw eigenvalues vs sklearn", raw["lam"], lib.explained_variance_)
    add("raw components vs sklearn",
        my_align_signs(raw["W"], lib.components_.T), lib.components_.T)

    Z = my_standardize(my_centre(X, my_mean(X)))[0]     # give sklearn the same Z
    lib_z = PCA(n_components=p).fit(Z)
    add("std eigenvalues vs sklearn", std["lam"], lib_z.explained_variance_)
    add("std components vs sklearn",
        my_align_signs(std["W"], lib_z.components_.T), lib_z.components_.T)

    R = np.corrcoef(X, rowvar=False)                    # independent route
    add("std eigenvalues vs numpy corrcoef", std["lam"],
        np.linalg.eigvalsh(R)[::-1])
    add("R vs numpy corrcoef", std["C"], R)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ sidebar
Xdf, y = get_data()
names = list(Xdf.columns)
n, p = Xdf.shape

st.sidebar.title("PCA from Scratch")
st.sidebar.caption("Omar Gomaa  ·  DS 5020  ·  UCI Wine")
standardize = st.sidebar.toggle(
    "Standardize the data", value=True,
    help="Off = covariance matrix C on raw units.  On = correlation matrix R.")
section = st.sidebar.radio("Section", [
    "1 · The data",
    "2 · Why standardize",
    "3 · Eigenvalues and scree",
    "4 · Components and loadings",
    "5 · Power iteration",
    "6 · Verification",
])
st.sidebar.divider()
st.sidebar.caption(
    "Every number here is computed by the functions in `src/methods.py`. "
    "scikit-learn is used only in section 6.")

res = pca_all_steps(standardize)
mode = "standardized (correlation R)" if standardize else "raw (covariance C)"


# ------------------------------------------------------------- 1. the data
if section.startswith("1"):
    st.header("The data")
    st.write(
        f"UCI Wine: **{n} samples × {p} chemical measurements**, "
        f"{n * p:,} entries, **{int(Xdf.isna().sum().sum())} missing**. "
        "The cultivar label exists but never enters the computation.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Samples (n)", n)
    c2.metric("Measurements (p)", p)
    c3.metric("Missing values", int(Xdf.isna().sum().sum()))
    c4.metric("Cultivars", y.nunique())

    counts = y.value_counts().sort_index()
    st.write("**Cultivar counts** (held out of X): " +
             ",  ".join(f"cultivar {i} = {c}" for i, c in counts.items()))

    st.dataframe(Xdf, width="stretch", height=360)

    st.subheader("Why the scales matter")
    sj = Xdf.std(ddof=1)
    summary = pd.DataFrame({
        "mean": Xdf.mean(),
        "s_j": sj,
        "share of tr(C), raw": (sj ** 2) / (sj ** 2).sum(),
    }).sort_values("share of tr(C), raw", ascending=False)
    st.dataframe(summary.style.format(
        {"mean": "{:.3f}", "s_j": "{:.3f}", "share of tr(C), raw": "{:.4f}"}),
        width="stretch")
    st.info(
        f"Largest s_j is **{sj.idxmax()} = {sj.max():.3f}**, smallest is "
        f"**{sj.idxmin()} = {sj.min():.3f}** — a ratio of "
        f"**{sj.max() / sj.min():,.0f}**. Assumption 6 (comparable scales) "
        "fails, which is why the default here is standardized.")


# ------------------------------------------------------- 2. why standardize
elif section.startswith("2"):
    st.header("Raw versus standardized")
    st.write("Flip the sidebar toggle and watch PC1 change meaning.")

    raw, std = pca_all_steps(False), pca_all_steps(True)
    left, right = st.columns(2)
    for col, tag, d in [(left, "RAW — covariance C", raw),
                        (right, "STANDARDIZED — correlation R", std)]:
        with col:
            st.subheader(tag)
            st.metric("PC1 share of total variance", f"{d['r'][0] * 100:.2f} %")
            st.metric("λ₁", f"{d['lam'][0]:,.4g}")
            top = np.argsort(-np.abs(d["W"][:, 0]))[:4]
            st.write("**PC1 largest loadings**")
            st.dataframe(pd.DataFrame({
                "variable": [names[j] for j in top],
                "loading": [d["W"][j, 0] for j in top],
            }).style.format({"loading": "{:+.3f}"}),
                hide_index=True, width="stretch")

    st.warning(
        "On raw units PC1 is **99.81 %** of the variance and is essentially the "
        "proline axis (loading ≈ 1.000). That is not chemistry, it is units — "
        "proline is measured in the hundreds and contributes 99.77 % of tr(C) "
        "before PCA even runs. Standardizing gives every variable a variance "
        "of 1, so tr(R) = p = 13.")
    st.caption(f"tr of the current matrix = {res['total']:.10g}  "
               f"({'should be p = 13' if standardize else 'raw units'})")


# -------------------------------------------------- 3. eigenvalues / scree
elif section.startswith("3"):
    st.header("Eigenvalues and the scree plot")
    st.caption(f"Currently showing the {mode} analysis.")

    k = st.slider("Number of components kept (k)", 1, p, 3)
    rho_k = res["rho"][k - 1]
    k90 = my_choose_k(res["rho"], 0.90)

    c1, c2, c3 = st.columns(3)
    c1.metric(f"ρ_{k} — variance explained by k = {k}", f"{rho_k * 100:.1f} %")
    c2.metric("k from the 90 % rule", k90 if k90 else "—")
    c3.metric("λ above 1", int((res["lam"] > 1).sum()) if standardize else "n/a")

    fig, ax = plt.subplots(figsize=(9, 4.2))
    idx = np.arange(1, p + 1)
    bars = ax.bar(idx, res["lam"], color="#1E3A8A", alpha=0.85, label="λ_i")
    for b in bars[:k]:
        b.set_color("#C8102E")
    ax.set_xlabel("component")
    ax.set_ylabel("eigenvalue λ_i", color="#1E3A8A")
    ax.set_xticks(idx)
    if standardize:
        ax.axhline(1.0, color="#047857", linestyle="--", linewidth=1.2,
                   label="λ = 1 (the average, since tr(R)/p = 1)")

    ax2 = ax.twinx()
    ax2.plot(idx, res["rho"] * 100, color="#B45309", marker="o",
             linewidth=1.8, label="cumulative %")
    ax2.axhline(90, color="#B45309", linestyle=":", linewidth=1)
    ax2.set_ylabel("cumulative variance explained (%)", color="#B45309")
    ax2.set_ylim(0, 105)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)

    st.dataframe(pd.DataFrame({
        "component": idx,
        "λ_i": res["lam"],
        "r_i": res["r"],
        "cumulative ρ_i": res["rho"],
    }).style.format({"λ_i": "{:.4f}", "r_i": "{:.4f}",
                     "cumulative ρ_i": "{:.4f}"}),
        hide_index=True, width="stretch", height=300)

    if standardize:
        gap = (res["lam"][3] - res["lam"][4]) / res["lam"][3]
        st.info(
            f"**Why I report k = 3 and not k = 8.** The 90 % rule returns "
            f"**k = {k90}**. But λ₄ = {res['lam'][3]:.3f} and "
            f"λ₅ = {res['lam'][4]:.3f} — a gap of only **{gap * 100:.1f} %** — "
            "so Assumption 8 (distinct eigenvalues) fails and PC4 and PC5 are "
            "not individually identified. The algorithm answers *how many "
            "components to compress with*; k = 3 answers *how many I am "
            "willing to interpret*.")


# --------------------------------------------- 4. components and loadings
elif section.startswith("4"):
    st.header("The first two components")
    st.caption(f"Currently showing the {mode} analysis.")

    T = res["T"]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for cult in sorted(y.unique()):
        m = (y.to_numpy() == cult)
        ax.scatter(T[m, 0], T[m, 1], s=34, alpha=0.85, edgecolor="white",
                   linewidth=0.5, color=CULTIVAR_COLOURS[cult],
                   label=f"cultivar {cult}")
    ax.axhline(0, color="#9CA3AF", linewidth=0.6)
    ax.axvline(0, color="#9CA3AF", linewidth=0.6)
    ax.set_xlabel(f"PC1  ({res['r'][0] * 100:.1f} % of variance)")
    ax.set_ylabel(f"PC2  ({res['r'][1] * 100:.1f} % of variance)")
    ax.legend(frameon=False)
    fig.tight_layout()

    left, right = st.columns([3, 2])
    left.pyplot(fig)
    with right:
        st.subheader("Loadings")
        load = pd.DataFrame({"PC1": res["W"][:, 0], "PC2": res["W"][:, 1]},
                            index=names)
        st.dataframe(load.style.format("{:+.3f}").background_gradient(
            cmap="RdBu", vmin=-0.6, vmax=0.6), width="stretch",
            height=500)

    st.success(
        "The cultivar labels were **never given to the algorithm** — they only "
        "colour the points afterwards. PC1 and PC2 separate all three "
        "cultivars on chemistry alone.")

    means = pd.DataFrame(
        [[c, T[(y.to_numpy() == c), 0].mean(), T[(y.to_numpy() == c), 1].mean()]
         for c in sorted(y.unique())],
        columns=["cultivar", "mean PC1", "mean PC2"])
    st.dataframe(means.style.format({"mean PC1": "{:+.3f}",
                                     "mean PC2": "{:+.3f}"}),
                 hide_index=True, width="stretch")


# ------------------------------------------------------- 5. power iteration
elif section.startswith("5"):
    st.header("The from-scratch eigensolver")
    st.caption(f"Currently showing the {mode} analysis.")
    st.write(
        "Power iteration with deflation. Each component is found by "
        "multiplying by the matrix and renormalising until the vector stops "
        "moving (tolerance 1e-12), then λ is read off as the Rayleigh "
        "quotient wᵀAw. Deflation subtracts λwwᵀ from a **copy**, so C "
        "survives and tr(C) stays the full variance.")

    iters = res["iters"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Iterations for PC1", int(iters[0]))
    c2.metric("Iterations for PC4", int(iters[3]))
    c3.metric("Total iterations", int(iters.sum()))

    fig, ax = plt.subplots(figsize=(9, 3.8))
    cols = ["#C8102E" if i == int(np.argmax(iters)) else "#1E3A8A"
            for i in range(p)]
    ax.bar(np.arange(1, p + 1), iters, color=cols, alpha=0.9)
    ax.set_xlabel("component")
    ax.set_ylabel("power-iteration steps")
    ax.set_xticks(np.arange(1, p + 1))
    fig.tight_layout()
    st.pyplot(fig)

    ratio = pd.DataFrame({
        "component": np.arange(1, p + 1),
        "λ_i": res["lam"],
        "steps": iters,
        "λ_{i+1}/λ_i": np.append(res["lam"][1:] / res["lam"][:-1], np.nan),
    })
    st.dataframe(ratio.style.format({"λ_i": "{:.4f}", "steps": "{:.0f}",
                                     "λ_{i+1}/λ_i": "{:.4f}"}),
                 hide_index=True, width="stretch", height=300)

    if standardize:
        st.info(
            f"**Why PC4 is slow.** Convergence is governed by the ratio of "
            f"consecutive eigenvalues: the error after t steps shrinks like "
            f"(λ_{{i+1}}/λ_i)^t. For PC1 that ratio is "
            f"{res['lam'][1] / res['lam'][0]:.3f} and it takes "
            f"{int(iters[0])} steps; for PC4 the ratio is "
            f"{res['lam'][4] / res['lam'][3]:.3f} — almost 1 — and it takes "
            f"{int(iters[3])}. Same code, same tolerance; the data decides.")


# ----------------------------------------------------------- 6. verification
else:
    st.header("Verification against scikit-learn")
    st.write(
        "This is the only section that imports scikit-learn. Components are "
        "compared **after sign alignment**, because eigenvectors are defined "
        "only up to sign.")

    with st.spinner("Running both routes…"):
        table = library_check()

    st.dataframe(
        table.style.format({"max |diff|": "{:.2e}", "relative": "{:.2e}"}),
        hide_index=True, width="stretch")

    std_lam = table.loc[table["Comparison"] == "std eigenvalues vs sklearn",
                        "max |diff|"].iloc[0]
    std_W = table.loc[table["Comparison"] == "std components vs sklearn",
                      "max |diff|"].iloc[0]
    c1, c2 = st.columns(2)
    c1.metric("Standardized eigenvalues vs sklearn", f"{std_lam:.1e}")
    c2.metric("Standardized components vs sklearn", f"{std_W:.1e}")

    st.info(
        "The eigenvalues agree to machine precision. The components agree to "
        "about 1e-12 rather than 1e-15, and that is the stopping rule, not a "
        "bug: power iteration halts when the vector moves less than 1e-12, and "
        "the residual error in an eigenvector scales like the tolerance "
        "divided by the eigenvalue gap. Tighten the tolerance and the "
        "components tighten with it.")

    st.caption(
        "Reproduces section 2 of `src/run_real.py`; the recorded run is in "
        "`docs/run_real_output.txt`.")
