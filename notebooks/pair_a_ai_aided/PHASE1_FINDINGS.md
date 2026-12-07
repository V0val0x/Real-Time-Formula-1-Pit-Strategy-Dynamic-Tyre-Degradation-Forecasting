# Phase I Findings — Per-Chart Guide (Pair A)

> Added in response to the professors' Phase I feedback:
> *"The AI-aided pair needs to explain more clearly what each chart visualizes and what findings can be derived from it."*
>
> **Split:** Kirill documented the 4 interactive dashboard tabs (`interactive_dashboard.py` / `visualizations/phase1_interactive_dashboard.html`); Daniel documents the static scripts (`phase1_visual_analytics.py`, `red_bull_analysis.py`).

---

## Interactive Dashboard (`visualizations/phase1_interactive_dashboard.html`)

### Tab 1 — Verstappen vs Pérez (`#tab-driver`)

1. **Error distribution by driver (`#d-violin`)**
   - **What it shows:** Distribution of prediction residuals (`measured DegradationDelta - predicted`) for `VER`, `PER`, and optionally the rest of the field (`LapNumber > 1` green laps by default).
   - **Finding:** Overall green-lap errors sit close to zero for both Red Bull drivers, but `PER` has a slightly wider positive error tail (model under-predicts degradation) driven by specific races rather than a uniform gap.
2. **Mean error per race (`#d-race-bars`)**
   - **What it shows:** Mean residual per driver across each of the 8 Grand Prix sessions (`Year + Race`).
   - **Finding:** The VER vs PER gap is concentrated in `2023 Monaco` (where `PER` has much larger positive residuals), while `2024 Bahrain` shows elevated errors for both drivers — motivating Phase II hypotheses **H2** and **H3**.
3. **Lap-by-lap trace (`#d-trace`)**
   - **What it shows:** Measured `DegradationDelta` (solid) vs predicted (dotted) across lap numbers for `VER` and `PER` in a selected race.
   - **Finding:** Predictions track steady dry stints well in most races, but miss sudden race-specific pace swings and collapse near zero on pit/caution laps.
4. **What if the other driver had done the same lap? (`#d-flip`)**
   - **What it shows:** Histogram of `Pred - PredFlip` when every lap is re-predicted with only `IsVerstappen` flipped (`1 <-> 0`).
   - **Finding:** Flipping the driver flag shifts predictions by a small non-zero amount (not a spike at zero), proving the model uses `IsVerstappen`, which actually encodes "VER vs everyone else" rather than "VER vs PER".

---

### Tab 2 — Compounds and cliffs (`#tab-compound`)

1. **Predicted degradation over a fresh stint (`#c-curves`)**
   - **What it shows:** Simulated green-flag stint curves (`TyreLife` 1–40, fuel burning at `1.8 kg/lap`) for `SOFT`, `MEDIUM`, and `HARD` at the chosen track temperature and starting fuel, overlaid with measured averages and diamonds marking the first lap above the cliff threshold.
   - **Finding:** Curves stay fairly flat across mid-stint ages and depend strongly on starting fuel and temperature; changing the cliff threshold moves or removes the diamond markers.
2. **Laps until the cliff, by current tyre age (`#c-cliff`)**
   - **What it shows:** Output of `TyreDegradationModel.detect_tyre_cliff()` (`0.22 s/lap` threshold) across starting tyre ages `0..30`; shaded band marks `<= 2` laps remaining.
   - **Finding:** Cliff timing comes from scanning future model predictions against a fixed `0.22 s/lap` rule rather than a smooth curve inflection — motivating Phase II hypothesis **H4** (learned cliff vs engineered rule).
3. **Cliff timing across temperatures (`#c-heat`)**
   - **What it shows:** Heatmap of predicted cliff lap across all simulated `TrackTemp` values (`22–44 °C`) and starting tyre ages for one compound.
   - **Finding:** Predicted cliff timing shifts abruptly across narrow temperature bands (especially around `34–38 °C`), suggesting `TrackTemp` acts as a track/session regime switch (**H2**).

---

### Tab 3 — Safety car periods (`#tab-sc`)

1. **How slow the laps really were vs what the model was trained on (`#s-label`)**
   - **What it shows:** Actual slowdown (`LapTimeSeconds` minus the driver's median green lap in that race) compared against the training target `DegradationDelta` on `SC`, `VSC`, `In-lap`, and `Out-lap` rows.
   - **Finding:** Caution and pit laps are `13–43 s` slower than normal racing laps, yet their training label `DegradationDelta` is `0.0` (because `f1_data.py` filled missing baseline deltas with `0`).
2. **What if a normal lap were run under SC or VSC? (`#s-flip`)**
   - **What it shows:** Change in predicted degradation when every green lap is re-predicted with `IsSafetyCar=True` or `IsVSC=True` while holding all other features fixed.
   - **Finding:** Switching either flag on immediately pushes predicted degradation down toward `0 s` — motivating Phase II hypothesis **H1** (zero-label flag shortcut).
3. **Race timeline (`#s-trace`)**
   - **What it shows:** Lap-by-lap `LapTimeSeconds`, training label, and model prediction over a race with `SC` and `VSC` periods shaded.
   - **Finding:** Inside shaded `SC`/`VSC` bands, real lap times spike upward while both the training label and the model prediction drop to ~`0 s`.

---

### Tab 4 — Pit laps and temperature (`#tab-pit`)

1. **Error by lap type (`#p-box`)**
   - **What it shows:** Residual distribution (`measured - predicted`) split across `Green`, `In-lap`, `Out-lap`, `SC`, `VSC`, and `Yellow` laps.
   - **Finding:** `Out-lap`, `SC`, and `VSC` errors look artificially small because the model has input flags for them and learned to output `~0`; `In-lap` has no input flag, so it produces the largest errors when the model predicts normal green degradation against a `0` label.
2. **Measured label on pit laps (`#p-zero`)**
   - **What it shows:** Share of `In-lap` and `Out-lap` rows whose `DegradationDelta == 0`, next to their measured slowdown relative to green pace.
   - **Finding:** Nearly all pit laps carry a `0.0` training label despite being tens of seconds slower than green laps.
3. **Error vs track temperature (`#p-scatter`)**
   - **What it shows:** Green-lap residuals vs `TrackTemp`, colored by race or compound.
   - **Finding:** Each race occupies a narrow, largely distinct temperature range (e.g. `2024 Bahrain` at `22–24 °C`, `2023 Monza` at `41–44 °C`), making race effects and temperature effects hard to separate.
4. **Temperature sweep (`#p-pdp`)**
   - **What it shows:** Average model prediction when all green laps are replayed at fixed `TrackTemp` values (`22–44 °C`), alongside measured per-race averages at each race's median temperature.
   - **Finding:** The temperature sweep jumps sharply between race temperature bands rather than rising smoothly with heat, motivating **H2** in Phase II.

---

## Static Scripts (`phase1_visual_analytics.py`, `red_bull_analysis.py`)

- *Daniel TODO (D8):* add per-figure "What it shows / Finding" notes for the static Phase I PNGs here.
