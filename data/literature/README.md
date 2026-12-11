# Digitised literature data

Numbers read from published papers, committed so every result in `docs/SOURCES.md` can be
rerun. Each file's header gives the source, the figure or table, how it was read, and its
accuracy. Where a value was read off a figure rather than a table, the file says so.

| file | source | SOURCES |
|---|---|---|
| `grift2020_cd_vs_depth.csv` | Grift (2020) thesis Fig. 2.4 — plate C_D against immersion depth | §159 |
| `grift2020_entrainment_rate.csv` | Grift (2020) thesis Fig. 2.11c — wake entrainment rate against acceleration | §159 |
| `cr06_fig3_measured.csv` | Cabrera, Ruina & Kleshnev (2006) Fig. 3 — one women's single's measured boat velocity, handle force, leg and back displacement and oar angle; extracted from the open preprint's vector figure by `research/cr06/extract_fig3.py` | §§45–60 |
| `kleshnev2005_onwater_vs_machines.csv` | Kleshnev (2005) ISBS, Table 1 — on-water single against two machines | §159 |
| `buckeridge2015_foot_force.csv` | Buckeridge, Bull & McGregor (2015) Scand J Med Sci Sports, Tables 3–6 — twenty elite women on an instrumented ergometer: foot force ratio at maximum handle force, average resultant, footplate angle, asymmetries | §177 |
| `vieira2017_cop.csv` | Vieira et al. (2017) PLoS ONE (CC-BY), Figs 3–4 — footplate centre of pressure (mm from the heel) through one rower's drive, and the group's mean at peak force and over the drive; digitised by `research/cr06/extract_vieira2017.py` | §177 |
| `grift2021_kinematics.csv`, `grift2021_forces.csv` | Grift, Tummers & Westerweel (2021) JFM 918 A29 (open access), Figs 4(b), 7(b), 9(a) — a 1:2 sweep blade's oar angle and tip path (an on-water M4− stroke, robot-reproduced) and the measured F_n, F_t (three realisations); extracted from the vector figures by `research/blade/extract_grift2021.py`, axes from the printed tick labels | §184 |
| `robert2019_trial154.csv` | Robert, Leroyer, Barré, Queutey & Visonneau (2019) J. Mar. Sci. Technol. 24 (CC BY 4.0, HAL hal-02394848), Figs 3 and 7 — the imposed oar angular velocity against sweep angle, and trial 154's measured F_x, F_y, F_z, M_z of a full-size blade on a bending oar; extracted from the vector figures by `research/blade/extract_robert2019.py`, axes from the gridlines and printed tick values | §185 |
| `robert2019_immersion.csv` | the same paper, Fig. 8 — measured M_z against sweep angle at immersion angles 9.5, 10.5, 11.5° (the first published force-against-immersion data for a rowing blade found here) | §187 |
| `leroyer_jh12_flat_blade.csv` | Leroyer, Barré, Wackers, Kobus & Queutey, 12th Journées de l'Hydrodynamique (open), Figs 8–11 — the LMF towing tank's measured C_l, C_d (against incidence at the blade centre) and F_x, F_y (against θ) for a flat 0.7-scale scull blade on a rigid shaft (the Barré & Kobus 2010 benchmark); extracted by `research/blade/extract_leroyer_jh12.py`, axes from the printed ticks | §191 |
| `pitto2024_elbow_drive.csv` | Pitto, Ertel, Simon, Gauchard & Mornieux 2024, *Appl. Sci.* 14:9055 (CC BY), Fig. 2 — mean elbow flexion through the drive of 12 national-level male scullers on water; digitised from the published figure. Builds the arm draw's clock (`coxswain/crew/arm_draw.py`); `pitto2024_elbow_recovery.csv`, the same figure through the recovery, builds the arms' return | §209 |
| `chen1986_elbow_hyperextension.csv` | Chen (1986) OSU dissertation (Engin's lab; published as Engin & Chen 1987, *J Biomech Eng* 109:318), Table 5.3 — cubic coefficients of the passive moment beyond full elbow extension, ten men, 0 to ~20° past extension; typed from the table, column means checked against the printed mean | §294 |
| `pitto2024_trunk_inclination.csv` | the same paper, Fig. 2 middle column — mean T6, L2 and pelvis inclination from vertical through the stroke, on the split clock; digitised. The T6 course is the trunk's segment clock (`coxswain/crew/body_options.SegmentClock.pitto2024_trunk`) | §211 |
| `filter2009_wind_2000m.csv` | Filter (2009) *The System Crew – Boat*, p. 19 — change of 2000 m times (s) for 1x, 2−, 4−, 8+ in head, tail and cross winds of 1–6 m/s at 0/30/60/90°; typed from the printed table, two printed anomalies flagged in the header | §301 |
| `knight_hefner1937_hover.csv` | Knight & Hefner (1937) NACA TN 626, Tables I-II — model rotors' static thrust against collective (2 and 3 blades); their C_T is twice the modern one | BEMT validation (`tests/unit/test_bemt.py`, SOURCES §302) |
| `mueller_torres_rect_markers.csv` | Mueller & Torres, Univ. Notre Dame / NRL report (N00173-98-C-2025), Fig. A.41–A.42 — C_L and C_D of thin rectangular plates, AR 0.5–1.25, Re 1e5, through stall to 40–49°: every plotted marker, found on the report's scan by template matching and series tracing (`research/aero/mueller_torres_markers.py` with the `markertrace` package; axis residual 0.004); C_L and C_D paired within 0.25°; AR 1.5–2 not separable | the oar blade past stall, `oar_air.MUELLER_TORRES_STALL` (§305) |
| `ortiz2015_fig4c_cn.csv` | Ortiz, Rival & Wood (2015), *Energies* 8:2438 (CC BY), Fig. 4c — free-stream C_N of thin rectangular plates, AR 0.4–9, 0–90°, extracted from the PDF's vector graphics (`research/aero/ortiz_fig4c_extract.py`) | the plate beyond Mueller & Torres's data, `oar_air.ORTIZ_CN` (§305) |
| `winter1936_rect_cn.csv` | Winter (1936), NACA TM 798, Fig. 3 — C_N of rectangular plates, AR 0.35, 0.5 and 2, from 35° (AR 2 to 40°: merges with another curve beyond); **read by eye** at the plotted points (series are set by line style, which detection cannot follow) | the third laboratory past stall, validation only, `oar_air.WINTER_CN` (§305) |
| `caradonna_tung1981_hover.csv` | Caradonna & Tung (1981) NASA TM 81232 — two-bladed hover rotor, C_T at 5/8/12 deg collective | BEMT's known overprediction on a strong-wake rotor (SOURCES §302) |

Not here, deliberately:
- **Commercial or private data** — [BR24] (BioRow), the coxing race recordings, cox-box
  exports and transcripts — live in the gitignored `data/local/`. Only derived numbers
  enter the repository.
- **The papers themselves** (copyright) — downloaded copies sit in `data/local/literature/`.
