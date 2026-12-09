"""
CS 230 Final Project: Global Power Plants Interactive Data Explorer (6 Countries)
Name: Jose Javier Bueno Barreiro
Section: 6
Dataset Used: power_plants_6_countries(in).csv (Global Power Plant Database - 6 Countries, 11,323 plants)
App URL: https://global-power-plants-jose.streamlit.app
Description: An interactive Streamlit application designed for an Energy Infrastructure & Grid
Reliability Planner evaluating 11,323 power plants across 6 countries (Brazil, Canada, France,
Germany, India, United Kingdom) and 14 fuel technologies, comparing installed capacity (MW),
commissioning eras, 2017 estimated generation (GWh), and estimation methodology coverage.
LLMs Used: Gemini (used as a coding, debugging, and design partner)
References: Streamlit Documentation, Pandas Documentation, PyDeck Documentation, Matplotlib Documentation
"""

import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import pydeck as pdk

# Configure Streamlit page layout
st.set_page_config(page_title="Global Power Plants Explorer", layout="wide")


# #[STR_CLEAN] AUGMENT – added regex replacements to preserve Roman numerals II and III after .str.title()
# Original AI version (commented out for comparison):
# def clean_power_plant_text(df: pd.DataFrame) -> pd.DataFrame:
#     cleaned_df = df.copy()
#     cleaned_df["name_clean"] = (
#         cleaned_df["name"]
#         .astype(str)
#         .str.strip()
#         .str.split()
#         .str.join(" ")
#         .str.title()
#     )
#     cleaned_df["primary_fuel_clean"] = (
#         cleaned_df["primary_fuel"]
#         .astype(str)
#         .str.strip()
#         .str.title()
#     )
#     cleaned_df["est_note_2017_clean"] = (
#         cleaned_df["estimated_generation_note_2017"]
#         .fillna("NO-ESTIMATION")
#         .astype(str)
#         .str.strip()
#         .str.upper()
#     )
#     return cleaned_df
#
# What I added and why: Calling .str.title() turned Roman numerals like "AVG I-II" and
# "Aparecida Parte III" into "Avg I-Ii" and "Aparecida Parte Iii". I added two word-boundary
# regex replacements right after .str.title() so "II" and "III" stay uppercase, and also
# standardized country_long into country_clean.
def clean_power_plant_text(df: pd.DataFrame) -> pd.DataFrame:
    cleaned_df = df.copy()
    # Collapse multiple internal spaces, convert to Title Case, and restore Roman numerals II and III
    cleaned_df["name_clean"] = (
        cleaned_df["name"]
        .astype(str)
        .str.strip()
        .str.split()
        .str.join(" ")
        .str.title()
        .str.replace(r"\bIii\b", "III", regex=True)
        .str.replace(r"\bIi\b", "II", regex=True)
    )
    # Standardize country_long strings cleanly
    cleaned_df["country_clean"] = (
        cleaned_df["country_long"]
        .astype(str)
        .str.strip()
        .str.title()
    )
    # Standardize primary_fuel strings cleanly
    cleaned_df["primary_fuel_clean"] = (
        cleaned_df["primary_fuel"]
        .astype(str)
        .str.strip()
        .str.title()
    )
    # Normalize 2017 estimation methodology tags
    cleaned_df["est_note_2017_clean"] = (
        cleaned_df["estimated_generation_note_2017"]
        .fillna("NO-ESTIMATION")
        .astype(str)
        .str.strip()
        .str.upper()
    )
    return cleaned_df


# #[DICT_DRIVEN] AUGMENT – added units, plain-language descriptions, and chart colors to AI's metric map
# Original AI version (commented out for comparison):
# METRIC_OPTIONS = {
#     "capacity_mw": "Capacity",
#     "estimated_generation_gwh_2017": "Estimated Generation 2017",
# }
METRIC_OPTIONS = {
    "capacity_mw": {
        "label": "Installed Capacity",
        "unit": "MW",
        "description": "Maximum rated electrical power output of each facility under standard conditions.",
        "color": "#1b4965",
    },
    "estimated_generation_gwh_2017": {
        "label": "2017 Estimated Generation",
        "unit": "GWh",
        "description": "Modeled annual electricity generation in gigawatt-hours for 2017 (excludes NO-ESTIMATION plants).",
        "color": "#2a9d8f",
    },
    "implied_capacity_factor_pct": {
        "label": "Implied 2017 Capacity Factor",
        "unit": "%",
        "description": "Calculated as (Estimated Generation GWh * 1000) / (Capacity MW * 8760 hours) * 100.",
        "color": "#e76f51",
    },
}


# #[REUSE_FUNC] AUGMENT – added default parameters (min_plants, title_prefix) and empty-data handling
# Original AI version (commented out for comparison):
# def summarize_by_fuel(df, metric_col):
#     return df.groupby("primary_fuel_clean")[metric_col].agg(["count", "mean", "sum"]).reset_index()
def summarize_by_fuel(
    df: pd.DataFrame,
    metric_col: str = "capacity_mw",
    min_plants: int = 1,
    title_prefix: str = "Analysis",
) -> tuple[pd.DataFrame, str]:
    """Reusable aggregation helper supporting multiple metrics, summary tables, and chart titles."""
    if df.empty:
        return pd.DataFrame(), f"{title_prefix}: No matching plants"

    grouped = (
        df.groupby("primary_fuel_clean", as_index=False)[metric_col]
        .agg(plant_count="count", avg_value="mean", total_value="sum", max_value="max")
        .sort_values(by="avg_value", ascending=False)
    )
    grouped = grouped[grouped["plant_count"] >= min_plants]
    meta = METRIC_OPTIONS[metric_col]
    chart_title = f"{title_prefix}: Average {meta['label']} ({meta['unit']}) by Primary Fuel"
    return grouped, chart_title


# #[AI_REWRITE] REVISE / REWRITE – replaced AI's verbose index-based loop with a clean single-pass loop
# Original AI version (commented out for comparison):
# def manual_mean_calc(df, col_name):
#     valid_items = [df.iloc[idx][col_name] for idx in range(len(df)) if not pd.isna(df.iloc[idx][col_name])]
#     accumulator = 0
#     n = 0
#     for item in valid_items:
#         accumulator = accumulator + item
#         n = n + 1
#     return accumulator / n if n > 0 else 0
def manual_mean_calc(series: pd.Series) -> float:
    """Computes the arithmetic mean using a transparent step-by-step loop to cross-check Pandas .mean()."""
    # Start the total at 0.0 before adding values
    running_total = 0.0
    # Start the count of non-missing values at 0
    valid_count = 0
    # Loop through every value in the selected column
    for value in series:
        # Skip NaN entries so missing 2017 estimates do not break the sum
        if pd.notna(value):
            # Add the valid number to the running total and increment the count
            running_total += float(value)
            valid_count += 1
    # Handle the empty case so we never divide by zero
    if valid_count == 0:
        return 0.0
    # Divide the total by the valid count to get the mean
    return running_total / valid_count


# #[INPUT_CHECK] AUGMENT – added try/except type validation, non-negative bounds check, and empty-result check
# Original AI version (commented out for comparison):
# def apply_capacity_filter(df, min_mw):
#     return df[df["capacity_mw"] >= min_mw]
def apply_capacity_filter(df: pd.DataFrame, raw_min_mw: str) -> tuple[pd.DataFrame, str | None]:
    """Validates user text input for minimum capacity (MW) and returns filtered rows or a friendly warning."""
    try:
        min_mw = float(raw_min_mw)
    except (ValueError, TypeError):
        return pd.DataFrame(), "Invalid input: Please enter a valid number for Minimum Capacity (e.g., 10.0)."

    if min_mw < 0:
        return pd.DataFrame(), "Minimum Capacity cannot be negative. Please enter 0 or higher."

    filtered = df[df["capacity_mw"] >= min_mw].copy()
    if filtered.empty:
        return filtered, f"No power plants have an installed capacity of at least {min_mw:.1f} MW under your current filters."

    return filtered, None


@st.cache_data
def load_dataset(csv_filename: str = "power_plants_6_countries(in).csv") -> pd.DataFrame:
    """Loads the CSV using a relative path and engineers the implied 2017 capacity factor column."""
    if not os.path.exists(csv_filename):
        st.error(f"Dataset file '{csv_filename}' not found in the app directory.")
        st.stop()

    raw_df = pd.read_csv(csv_filename)
    df = clean_power_plant_text(raw_df)

    # Data transformation: compute implied 2017 capacity factor (%) where 2017 estimated GWh is available
    # Formula: (GWh * 1,000 MWh/GWh) / (MW * 8,760 hours/year) * 100
    df["implied_capacity_factor_pct"] = (
        (df["estimated_generation_gwh_2017"] * 1000.0) / (df["capacity_mw"] * 8760.0)
    ) * 100.0
    return df


def main():
    df = load_dataset()

    st.title("Global Power Plants: Capacity, Generation & Estimation Explorer")
    st.markdown(
        """
        **Intended User:** Energy Infrastructure & Grid Reliability Planner  
        **Data Story:** Across Brazil, Canada, France, Germany, India, and the United Kingdom, power fleets
        span large hydroelectric dams, nuclear reactors, solar farms, wind turbines, and thermal plants.
        Use the sidebar controls to filter by country and fuel technology, and compare installed capacity,
        modeled 2017 output, and estimation model coverage.
        """
    )

    # Sidebar Controls (6 meaningful inputs changing analysis, charts, and map)
    st.sidebar.header("Explore & Filter Fleet")

    country_options = sorted(df["country_clean"].unique().tolist())
    selected_countries = st.sidebar.multiselect(
        "1. Countries:",
        options=country_options,
        default=country_options,
    )

    fuel_options = sorted(df["primary_fuel_clean"].unique().tolist())
    selected_fuels = st.sidebar.multiselect(
        "2. Primary Fuel Technologies:",
        options=fuel_options,
        default=["Hydro", "Oil", "Biomass", "Wind", "Nuclear", "Solar"],
    )

    est_filter = st.sidebar.radio(
        "3. 2017 Estimation Coverage Filter:",
        options=["All Plants", "Modeled Estimates Only", "NO-ESTIMATION Only"],
        index=0,
    )

    year_filter_mode = st.sidebar.selectbox(
        "4. Commissioning Era:",
        options=["All Years (Including Unknown)", "Pre-2000", "2000–2009", "2010–2018"],
        index=0,
    )

    selected_metric = st.sidebar.selectbox(
        "5. Primary Comparison Metric:",
        options=list(METRIC_OPTIONS.keys()),
        format_func=lambda key: f"{METRIC_OPTIONS[key]['label']} ({METRIC_OPTIONS[key]['unit']})",
    )

    raw_min_mw = st.sidebar.text_input(
        "6. Minimum Installed Capacity (MW):",
        value="0.0",
    )

    # Guard against empty country or fuel multiselect
    if not selected_countries:
        st.warning("Select at least one Country in the sidebar to display results.")
        st.stop()

    if not selected_fuels:
        st.warning("Select at least one Primary Fuel Technology in the sidebar to display results.")
        st.stop()

    # Multi-condition filtering (AND logic across country, fuel, estimation status, commissioning era, and capacity)
    filtered_df = df[
        (df["country_clean"].isin(selected_countries))
        & (df["primary_fuel_clean"].isin(selected_fuels))
    ].copy()

    if est_filter == "Modeled Estimates Only":
        filtered_df = filtered_df[filtered_df["est_note_2017_clean"] != "NO-ESTIMATION"]
    elif est_filter == "NO-ESTIMATION Only":
        filtered_df = filtered_df[filtered_df["est_note_2017_clean"] == "NO-ESTIMATION"]

    if year_filter_mode == "Pre-2000":
        filtered_df = filtered_df[filtered_df["commissioning_year"] < 2000]
    elif year_filter_mode == "2000–2009":
        filtered_df = filtered_df[
            (filtered_df["commissioning_year"] >= 2000) & (filtered_df["commissioning_year"] <= 2009)
        ]
    elif year_filter_mode == "2010–2018":
        filtered_df = filtered_df[filtered_df["commissioning_year"] >= 2010]

    filtered_df, cap_error = apply_capacity_filter(filtered_df, raw_min_mw)
    if cap_error:
        st.warning(cap_error)
        st.stop()

    # Metric explanation banner + Manual Loop vs. Pandas verification
    meta = METRIC_OPTIONS[selected_metric]
    st.info(f"**{meta['label']} ({meta['unit']}):** {meta['description']}")

    manual_avg = manual_mean_calc(filtered_df[selected_metric])
    pandas_avg = float(filtered_df[selected_metric].mean()) if filtered_df[selected_metric].notna().any() else 0.0

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Matching Power Plants", f"{len(filtered_df):,}")
    kpi2.metric("Total Fleet Capacity", f"{filtered_df['capacity_mw'].sum():,.1f} MW")
    kpi3.metric(f"Avg {meta['label']} (Pandas)", f"{pandas_avg:,.2f} {meta['unit']}")
    kpi4.metric(f"Avg {meta['label']} (Manual Loop)", f"{manual_avg:,.2f} {meta['unit']}")

    # Question 1: How does average capacity / generation / capacity factor compare across fuel types?
    st.subheader("1. Average Performance by Primary Fuel Type")
    valid_metric_df = filtered_df.dropna(subset=[selected_metric])

    if valid_metric_df.empty:
        st.warning(
            f"None of the {len(filtered_df)} filtered plants have numeric data for "
            f"'{meta['label']}'. Try switching Estimation Coverage Filter to 'All Plants' or 'Modeled Estimates Only'."
        )
    else:
        summary_df, q1_title = summarize_by_fuel(valid_metric_df, metric_col=selected_metric, title_prefix="Q1")

        fig1, ax1 = plt.subplots(figsize=(9, 4.2))
        bars = ax1.bar(
            summary_df["primary_fuel_clean"],
            summary_df["avg_value"],
            color=meta["color"],
            edgecolor="#1d1d1d",
            alpha=0.9,
        )
        ax1.set_title(q1_title, fontsize=12, fontweight="bold", pad=12)
        ax1.set_xlabel("Primary Fuel Technology", fontsize=10)
        ax1.set_ylabel(f"Average {meta['label']} ({meta['unit']})", fontsize=10)
        ax1.tick_params(axis="x", rotation=30)
        ax1.grid(axis="y", linestyle="--", alpha=0.45)
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:,.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
        st.pyplot(fig1)

        fleet_summary, _ = summarize_by_fuel(
            filtered_df, metric_col=selected_metric, min_plants=3, title_prefix="Fleet Summary"
        )
        st.markdown(
            f"**Fleet Summary by Fuel (Min. 3 Plants) — Average {meta['label']} ({meta['unit']})**"
        )
        st.dataframe(fleet_summary, width="stretch")

    # Question 2: What proportion of plants in each fuel category rely on modeled estimates vs. NO-ESTIMATION?
    st.subheader("2. 2017 Estimation Methodology Share by Fuel Type")
    st.caption(
        "Interpretation Caution: Biomass, Storage, Cogeneration, Wave And Tidal, and Geothermal plants all carry "
        "NO-ESTIMATION tags (no modeled 2017 output). Coal, Gas, Oil, Nuclear, Waste, and most Wind plants use "
        "CAPACITY-FACTOR-V1, while Hydro, Solar, and some Wind plants use technology-specific models."
    )

    note_counts = (
        filtered_df.groupby(["primary_fuel_clean", "est_note_2017_clean"])
        .size()
        .unstack(fill_value=0)
    )
    note_pct = note_counts.div(note_counts.sum(axis=1), axis=0) * 100.0

    palette = ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51", "#6d597a"]
    fig2, ax2 = plt.subplots(figsize=(9, 4.2))
    note_pct.plot(
        kind="bar",
        stacked=True,
        ax=ax2,
        color=palette[: len(note_pct.columns)],
        edgecolor="#1d1d1d",
    )
    ax2.set_title("2017 Estimation Methodology Breakdown by Fuel Type (%)", fontsize=12, fontweight="bold", pad=12)
    ax2.set_xlabel("Primary Fuel Technology", fontsize=10)
    ax2.set_ylabel("Share of Plants (%)", fontsize=10)
    ax2.set_ylim(0, 105)
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=30, ha="right")
    ax2.legend(title="2017 Estimation Note", bbox_to_anchor=(1.02, 1), loc="upper left")
    st.pyplot(fig2)

    # Question 3: Where are these facilities located across the selected countries, and which plants rank highest?
    st.subheader("3. Plant Locations & Top Facilities")

    # #[DEPLOY] IDENTIFY & EXPLAIN
    # PyDeck uses Carto's built-in basemap styles by default without requiring an external Mapbox API key,
    # all data is loaded via a relative CSV path ('power_plants_6_countries(in).csv'), and I created
    # requirements.txt (streamlit, pandas, matplotlib, pydeck) so Streamlit Community Cloud installs all libraries.
    fuel_rgb_map = {
        "Hydro": [30, 136, 229, 190],
        "Oil": [229, 57, 53, 190],
        "Biomass": [67, 160, 71, 190],
        "Wind": [0, 172, 193, 190],
        "Nuclear": [142, 36, 170, 190],
        "Coal": [84, 110, 122, 190],
        "Gas": [251, 140, 0, 190],
        "Solar": [253, 216, 53, 210],
        "Waste": [141, 110, 99, 190],
        "Storage": [63, 81, 181, 190],
        "Other": [158, 158, 158, 190],
        "Wave And Tidal": [0, 137, 123, 190],
        "Cogeneration": [216, 27, 96, 190],
        "Geothermal": [109, 76, 65, 190],
    }
    map_df = filtered_df.dropna(subset=["latitude", "longitude"]).copy()
    map_df["fill_color"] = map_df["primary_fuel_clean"].map(
        lambda f: fuel_rgb_map.get(f, [100, 100, 100, 180])
    )
    # Scale marker radius in meters with a moderate multiplier and pixel bounds so markers stay crisp
    map_df["marker_radius"] = (map_df["capacity_mw"].clip(lower=1.0) ** 0.5) * 900

    # Auto-adjust zoom when viewing one country vs. multiple countries across continents
    zoom_level = 4.5 if len(selected_countries) == 1 else 1.5

    scatter_layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_df,
        get_position="[longitude, latitude]",
        get_radius="marker_radius",
        radius_min_pixels=4,
        radius_max_pixels=35,
        get_fill_color="fill_color",
        pickable=True,
        stroked=True,
        get_line_color=[20, 20, 20, 200],
        line_width_min_pixels=1,
    )
    view_state = pdk.ViewState(
        latitude=float(map_df["latitude"].mean()),
        longitude=float(map_df["longitude"].mean()),
        zoom=zoom_level,
        pitch=0,
    )
    tooltip = {
        "html": (
            "<b>{name_clean}</b> ({gppd_idnr})<br/>"
            "Country: {country_clean}<br/>"
            "Fuel: {primary_fuel_clean}<br/>"
            "Capacity: {capacity_mw} MW<br/>"
            "Commissioned: {commissioning_year}<br/>"
            "2017 Est. Gen: {estimated_generation_gwh_2017} GWh<br/>"
            "2017 Note: {est_note_2017_clean}"
        ),
        "style": {"backgroundColor": "#1b263b", "color": "#ffffff", "fontSize": "12px"},
    }
    st.pydeck_chart(pdk.Deck(layers=[scatter_layer], initial_view_state=view_state, tooltip=tooltip))

    # Display the top 10 filtered power plants sorted in descending order by the chosen metric
    st.markdown(f"**Top 10 Plants by {meta['label']} ({meta['unit']})**")
    display_cols = [
        "name_clean",
        "country_clean",
        "gppd_idnr",
        "primary_fuel_clean",
        "capacity_mw",
        "commissioning_year",
        "estimated_generation_gwh_2017",
        "implied_capacity_factor_pct",
        "est_note_2017_clean",
    ]
    top_plants = filtered_df.sort_values(by=selected_metric, ascending=False)[display_cols].head(10)
    st.dataframe(top_plants, width="stretch")


if __name__ == "__main__":
    main()