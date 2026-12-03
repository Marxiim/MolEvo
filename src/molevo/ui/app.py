import json

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from molevo.ea.engine import GeneticAlgorithm

N_COLS = 3
RATINGS = list(range(1, 11))


def viewer_html(sdf: str, uid: str, height: int = 260) -> str:
    """3D viewer (3Dmol.js) koji se može rotirati i zumirati mišem."""
    return f"""
    <div id="v{uid}" style="width:100%;height:{height}px;position:relative;"></div>
    <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
    <script>
      const v = $3Dmol.createViewer("v{uid}", {{backgroundColor: "white"}});
      v.addModel({json.dumps(sdf)}, "sdf");
      v.setStyle({{}}, {{stick: {{radius: 0.15}}, sphere: {{scale: 0.25}}}});
      v.zoomTo();
      v.render();
    </script>
    """


def new_run(pop_size: int, n_elite: int, seed: int) -> None:
    ga = GeneticAlgorithm(pop_size=pop_size, n_elite=n_elite, seed=seed)
    st.session_state["ga"] = ga
    st.session_state["population"] = ga.initial_population()
    st.session_state["log"] = []


st.set_page_config(page_title="MolEvo", layout="wide")
st.title("MolEvo: evolucija molekula uz ljudsku ocjenu")

with st.sidebar:
    st.header("Postavke")
    pop_size = st.number_input("Veličina populacije", 4, 20, 8)
    n_elite = st.number_input("Elitizam (koliko najboljih prelazi dalje)", 0, 4, 2)
    seed = st.number_input("Seed", 0, 10000, 1)
    if st.button("Pokreni novu evoluciju"):
        new_run(int(pop_size), int(n_elite), int(seed))
        st.rerun()

if "ga" not in st.session_state or "population" not in st.session_state:
    new_run(int(pop_size), int(n_elite), int(seed))

ga = st.session_state["ga"]
pop = st.session_state["population"]

st.subheader(f"Generacija {pop.generation}")
st.caption(
    "Okreni molekulu mišem, zumiraj kotačićem, "
    "pa ocijeni od 1 (loša) do 10 (odlična)."
)

cols = st.columns(N_COLS)
keys = {}
for idx, ind in enumerate(pop.individuals):
    with cols[idx % N_COLS]:
        with st.container(border=True):
            uid = f"{pop.generation}_{idx}"
            components.html(viewer_html(ind.sdf, uid), height=270)
            st.code(ind.smiles, language=None)
            if ind.is_rated:
                st.success(f"Elita, ocjena iz prošle generacije: {ind.rating:g}")
            else:
                key = f"r_{pop.generation}_{idx}"
                keys[idx] = key
                st.radio(
                    "Ocjena",
                    RATINGS,
                    index=None,
                    horizontal=True,
                    key=key,
                )

ready = all(st.session_state.get(k) is not None for k in keys.values())

if st.button("Sljedeća generacija", type="primary", disabled=not ready):
    for idx, key in keys.items():
        pop.individuals[idx].rating = float(st.session_state[key])
    for ind in pop.individuals:
        st.session_state["log"].append(
            {
                "generation": pop.generation,
                "smiles": ind.smiles,
                "rating": ind.rating,
            }
        )
    st.session_state["population"] = ga.next_generation(pop)
    st.rerun()

if not ready:
    st.info("Ocijeni sve molekule da otključaš sljedeću generaciju.")

if ga.history:
    st.subheader("Napredak")
    hist = pd.DataFrame(ga.history).set_index("generation")
    st.line_chart(hist[["best", "mean"]])
    st.dataframe(hist[["best_smiles"]], use_container_width=True)

if st.session_state["log"]:
    csv = pd.DataFrame(st.session_state["log"]).to_csv(index=False).encode("utf-8")
    st.download_button("Preuzmi ocjene (CSV)", csv, "ocjene.csv", "text/csv")