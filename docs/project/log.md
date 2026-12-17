# Log

## 2026-12-02 NOTE (project-kickoff)
Proyecto adoptado en la suite de investigación con la fase 1 (árbol CART verificado contra sklearn) ya terminada. Brief v0.1 armado a partir del material existente y una entrevista. Las corridas de equivalencia y los benchmarks de la fase 1 son controles de corrección del software, no experimentos, y no se registran acá. Excepciones locales a CONVENTIONS.md en `CLAUDE.md`.

## 2026-12-02 NOTE (research-framing)
Preguntas v0.1 activas. Q1 (principal, comparativa): si la familia de muestreo inspirada en los LLM (ponderación por ganancia con temperatura, top-k y top-p) logra un mejor compromiso error de cada árbol vs ρ que RF, ExtraTrees y Dietterich; H1.1 (menos varianza que RF con igual accuracy) y H1.2 (mejor curva que los tres). Q2 (dos etapas) y Q3 (máximos locales) secundarias, condicionadas a que Q1 salga mal. Sin congelar: se propone congelar después de literature-scout y antes de mirar resultados de bosques.

## 2026-12-02 NOTE (literature-scout)
Literatura v0.1 activa: 17 referencias (16 activas, 1 duplicada), 2 rondas (búsqueda en OpenAlex y citas). Hallazgo principal: el muestreo de cortes según la ganancia ya existe (Ali 1995, R7; Multinomial RF, R4/R6; mecanismo exponencial, R11; GRASP, R9/R10) y Dietterich (R3) lo propuso como "an obvious next step"; nadie mide ρ, fuerza ni varianza para esa familia, ni usa temperatura sobre la ganancia cruda o top-k/top-p. Sugerencias para research-framing en la síntesis (Q2 ya implementada por R4/R6; agregar Multinomial RF a H1.2). Textos pendientes de conseguir: R7, R9, R10, R12, R14.

## 2026-12-02 NOTE (research-framing)
Preguntas v0.2: Q2 (sorteo en dos etapas) descartada porque Multinomial RF (R4, R6) ya la implementa; Multinomial RF pasa a ser método de comparación en Q1 y H1.2. Referencias de 02-literature.md reasignadas.

## 2026-12-02 NOTE (research-framing)
Preguntas congeladas en v1.0 por decisión del usuario, después de literature-scout y antes de entrenar ningún bosque. Desde ahora los cambios van a `## Deviations` de `01-questions.md`. Activas: Q1 (H1.1, H1.2) principal y Q3 (H3.1) secundaria; Q2 descartada.

## 2026-12-02 NOTE (diseño de la fase 2)
Variantes declaradas antes de ver resultados de bosques (`docs/decisions/0008`–`0011`, spec `.claude/specs/02-gain-weighted-selector.md`): familia principal softmax sobre `g/g_max` con temperatura, top-k y top-p; variante secundaria con `W_t/W_raíz · g`, que se reporta siempre y cuenta en el presupuesto de ajuste; normalización por la impureza del padre solo exploratoria; corrección por cantidad de umbrales solo como último recurso si Q1 y Q3 salen mal (exploratoria, como desvío). Selectores de comparación: Dietterich top-k (k = 20) y Multinomial RF. El rango de T no está calibrado: se fija con un piloto exploratorio de árboles sueltos después del M1 de la fase 2, sin mirar error ni ρ.

## 2026-12-02 E001 — Piloto de calibración de T (árboles sueltos)
- Hypothesis: none
- Kind: pilot (no hypothesis; split is train, not test; 04-design.md not frozen; no design-v* git tag; no data/manifest.json (test split not frozen))
- Split: train
- Commit: d14a3f1
- Config: experiments/configs/pilot_temperature.json (sha256 e3e6cc980b39)
- Seeds: 0,1,2,3,4
- Command: `uv run python experiments/pilot_temperature.py experiments/configs/pilot_temperature.json runs/E001`
- Outputs: runs/E001/
- Status: completed
- Result: 140 árboles (2 datasets sintéticos × 14 configuraciones × 5 semillas), 73 132 nodos internos, max_features=sqrt, sin predecir. Candidatos por nodo (mediana): ~8000 en la raíz, ~2400 a profundidad 1-2, ~300 a 3-5, ~70 a 6-9. Candidatos efectivos 1/Σp² en la raíz, scale=max: T=0.003 → 1.6-3.9; 0.01 → 16-44; 0.03 → 136-160; 0.1 → 494-619; 0.3 → ~2400-2800; 1 → ~7000 (casi uniforme). A profundidad 3-5: T≤0.03 → ~1; 0.1 → 4; 0.3 → 84-108. g_max (T=0) no baja con la profundidad: 0.03-0.06 en la raíz, 0.10-0.21 a profundidad ≥6; weight_fraction baja de 1 a ~0.005. scale=weight: T=1e-4 → 2-4 efectivos en todas las profundidades; 1e-3 → 73-162 en la raíz y 35-45 a 6-9 (casi todos). Tamaño: hasta T=0.1 (max) o 1e-4 (weight) igual que T=0 (194/370 hojas); con T=0.3 se duplica y con T=1 sube a 877-1141 hojas.
- Interpretation: T=1 con scale=max es casi uniforme, como se sospechaba: el rango útil de scale=max es ~0.003-0.3 y el de scale=weight ~1e-5-1e-2. El supuesto de 0008 de que la ganancia baja con la profundidad es falso para nuestra ganancia por nodo (sube); lo que baja es el peso del nodo, así que scale=weight sí hace el sorteo más parejo abajo. Aun normalizando por g_max, la cantidad efectiva de candidatos depende mucho de la profundidad porque la raíz tiene miles de umbrales vecinos casi iguales (relevante para 0009 y Q3). Con T alta los árboles crecen, no se achican.
- Next: Fijar la grilla de T en el diseño experimental (propuesta: max 0, 0.003, 0.01, 0.03, 0.1, 0.3; weight 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2); corregir la justificación de 0008 con una nota; seguir con el M2.

## 2026-12-03 NOTE (data-audit)
Datasets elegidos con criterios fijos y solo metadatos, antes de entrenar ningún bosque (`docs/decisions/0015`, `docs/project/03-data.md`): 29 de OpenML-CC18, numéricos y sin faltantes; 8 de ellos más 4 generadores sintéticos forman el grupo A (mecanismo). Sorteo por dataset con semilla 20261203: 10 de desarrollo y 19 apartados. Controles ciegos en `data-reports/profile.md`: 8 hallazgos (duplicados con clases en conflicto en kc1, kc2 y blood-transfusion; mfeat son los mismos dígitos en cuatro datasets). Ningún análisis relaciona atributos con la clase. Literatura: R18–R20.

## 2026-12-03 NOTE (data-audit)
Lista de datasets congelada por decisión del usuario: `experiments/datasets.csv` en `data/manifest.json` (entrada `datasets`, sha256 9c65fdcf26ca). Los 19 apartados no se cargan hasta las corridas confirmatorias.

## 2026-12-03 NOTE (experiment-design)
Diseño experimental activo (`docs/project/04-design.md`, decisión 0016), sin congelar. Un solo protocolo para todos los datasets: pool 2m, K = 20 conjuntos de entrenamiento sin reposición, bosques de 100 árboles. ρ̄ es la fracción de la varianza de un árbol que se debe al conjunto de entrenamiento, con la que la fórmula de varianza del proyecto vale exactamente. H1.1 y H1.2 son confirmatorias y se evalúan sobre 22 unidades (19 apartados con el par mfeat promediado, más 4 sintéticos), con Wilcoxon y Holm. H3.1 queda fuera del diseño. El dry run (`--self-test` de `analysis/`) encontró y corrigió un sesgo en la selección de configuraciones de H1.1. Literatura: R21–R23.

## 2026-12-04 E002 — Piloto del mecanismo en desarrollo: kc2, wdbc, diabetes, waveform, twonorm
- Hypothesis: none
- Kind: exploratory (no hypothesis; split is dev, not test; 04-design.md not frozen; no design-v* git tag)
- Split: dev
- Commit: a2305fd
- Config: experiments/configs/mechanism_pilot.json (sha256 600f27c0822e)
- Seeds: L_k: 0-19; bosque: 1000-1019
- Command: `uv run python experiments/mechanism.py experiments/configs/mechanism_pilot.json runs/E002 --unit kc2 --unit wdbc --unit diabetes  &&  ... --unit waveform --unit twonorm (dos procesos)`
- Outputs: runs/E002/
- Status: completed
- Result: 5 unidades de desarrollo (kc2, wdbc, diabetes, waveform, twonorm) × 5 métodos, todas las configuraciones (50-60 por unidad), K = 20 × M = 100; las identidades de forest_decomposition valen en todas. Familia: con T ≤ 0.03 (max) y T = 1e-4 (weight) queda igual a RF con ⌈√d⌉ (ρ̄, Brier de los árboles y hojas iguales dentro de ±2 %). Recién con T = 0.1 (max) baja ρ̄ 5-22 % frente a RF ⌈√d⌉ (twonorm 0.027→0.021, waveform 0.037→0.030, wdbc 0.041→0.033, diabetes 0.040→0.037, kc2 0.080→0.078) con el Brier de los árboles casi igual (−0.4 % a +2.4 %) y 0-25 % más hojas. ExtraTrees tiene la frontera más baja en waveform, twonorm y wdbc; Dietterich en diabetes. Figuras en runs/E002/figures/ (analysis/plot_mechanism.py).
- Interpretation: La grilla de T del diseño no cubre la curva: los 12 puntos de la familia caen en un racimo junto a RF ⌈√d⌉, así que H1.2 no podría comparar curvas. El primer movimiento aparece en T = 0.1 y va en la dirección esperada (menos ρ̄ sin más error de cada árbol), pero sin medir el ruido entre semillas no se puede decir si es real. Exploratorio: no es evidencia sobre H1.1 ni H1.2.
- Next: Ampliar la grilla de T de la familia (max hasta ~1-3, weight hasta ~1e-2) en las mismas unidades (E003) y revisar la cobertura antes de congelar el diseño.

## 2026-12-04 NOTE E002 correction
En el resultado de E002, la baja de ρ̄ con T = 0.1 (max) frente a RF ⌈√d⌉ es 3-22 %, no 5-22 %: kc2 baja 3 % (0.0803 → 0.0777); diabetes 8 %, wdbc 18 %, waveform 20 %, twonorm 22 %.

## 2026-12-04 E003 — Grilla de T ampliada de la familia en las unidades de E002
- Hypothesis: none
- Kind: exploratory (no hypothesis; split is dev, not test; 04-design.md not frozen; no design-v* git tag)
- Split: dev
- Commit: 67fece8
- Config: experiments/configs/mechanism_wide_t.json (sha256 c6358327c5db)
- Seeds: L_k: 0-19; bosque: 1000-1019
- Command: `uv run python experiments/mechanism.py experiments/configs/mechanism_wide_t.json runs/E003 --unit ... (dos procesos: waveform, twonorm, kc2 | wdbc, diabetes)`
- Outputs: runs/E003/
- Status: completed
- Result: Familia con T ∈ {0.2, 0.3, 0.5, 1, 2} (max) y {0.003, 0.01, 0.03} (weight), sin top_p, en las 5 unidades de E002 (K = 20, M = 100). Ahora la familia recorre la curva: ρ̄ baja de 0.040 a 0.015 (diabetes), 0.027 a 0.0043 (twonorm), 0.037 a 0.011 (waveform), 0.041 a 0.007 (wdbc) y 0.080 a 0.061 (kc2), con más error de cada árbol y 1.5-3 veces más hojas. A la vista de las figuras (runs/E003/figures, con E002), su frontera queda casi encima de la de Multinomial RF en waveform, wdbc y twonorm; ExtraTrees queda más abajo en twonorm y en la parte de bajo error de wdbc y waveform; Dietterich queda más abajo en diabetes; en kc2 todo cae en un rango de Brier de 0.014 y manda Multinomial RF. Accuracy del bosque con T alta (max): sube en twonorm (95.5 → 96.7 %) y wdbc (94.4 → 95.6 %), baja en waveform (82.9 → 81.4 %) y diabetes (75.9 → 74.7 %), igual en kc2.
- Interpretation: Con T entre 0.1 y 1 (max) o 0.003 y 0.03 (weight) la familia cubre el rango de ρ̄ de los competidores, así que la grilla del diseño debe moverse ahí. A simple vista, la familia no queda debajo de la frontera de los competidores: traza aproximadamente la misma curva que Multinomial RF. Sin el ruido entre semillas no se sabe qué diferencias son reales. Exploratorio.
- Next: Medir el ruido entre semillas (repetir algunas configuraciones con otros L_k) y proponer la grilla nueva de la familia para el diseño, antes de congelarlo.

## 2026-12-04 E004 — Réplica de E002+E003 en L_20-L_39 (ruido entre semillas)
- Hypothesis: none
- Kind: exploratory (no hypothesis; split is dev, not test; 04-design.md not frozen; no design-v* git tag)
- Split: dev
- Commit: 8f6d043
- Config: experiments/configs/mechanism_noise.json (sha256 b66888aafac7)
- Seeds: L_k: 20-39; bosque: 1020-1039
- Command: `uv run python experiments/mechanism.py experiments/configs/mechanism_noise.json runs/E004 --unit ... && ... mechanism_noise_wide_t.json runs/E004 --unit ... (dos procesos: waveform, twonorm, kc2 | wdbc, diabetes)`
- Outputs: runs/E004/
- Status: completed
- Result: Ruido de una corrida (desvío robusto por config, A=E002+E003 vs B=E004): rho 3-16 % relativo (twonorm 15, wdbc 16; resto <= 4), V_M 2-11 %, acc 0.14-0.44 pp, Brier del árbol <= 0.004. Delta-rho de H1.2 (familia - frontera) positivo en las 5 unidades en A y en B (0.0008-0.0099). Por competidor: familia debajo de RF en casi todas (A y B), encima de ExtraTrees en twonorm/waveform/wdbc y debajo en diabetes, ~0 contra Multinomial. V_M mínima con acc >= mejor RF - 0.5 pp: familia -13 a -28 % (A) y -3 a -53 % (B) en las 5 unidades; ExtraTrees y Multinomial en rangos parecidos. Salidas: runs/E004/seed_noise.txt, vm_at_rf_acc.txt.
- Interpretation: El ruido es chico frente a las diferencias familia-RF y el signo de Delta-rho se repite en las dos réplicas: la familia queda debajo de RF y apenas encima de la frontera de los competidores (sobre todo por ExtraTrees). La comparación a accuracy de RF es inestable porque elige el mejor RF por accuracy en test, que tiene ruido de ~0.3 pp.
- Next: Proponer la grilla nueva de la familia (T 0.1-2 max, 0.003-0.03 weight) para 04-design.md; el usuario decide.

## 2026-12-05 E005 — Piloto completo en desarrollo con la grilla de 0020
- Hypothesis: none
- Kind: exploratory (no hypothesis; split is dev, not test; 04-design.md not frozen; no design-v* git tag)
- Split: dev
- Commit: c475002
- Config: experiments/configs/mechanism_dev.json (sha256 600f27c0822e)
- Seeds: L_k: 0-19; bosque: 1000-1019; sintéticos: semillas < 10 000
- Command: `uv run python experiments/mechanism.py experiments/configs/mechanism_dev.json runs/E005 --unit first-order-theorem-proving --unit phoneme --unit mfeat-zernike --unit pc4 --unit kc2 --unit twonorm --unit threenorm  (proceso A) | ... --unit pendigits --unit mfeat-fourier --unit segment --unit diabetes --unit wdbc --unit waveform --unit ringnorm  (proceso B)`
- Outputs: runs/E005/
- Status: completed
- Result: 14 unidades (10 dev + 4 sintéticos), 5 métodos, grilla de 0020, sin errores (~24 h con 2 procesos). Selección de H1.1 en los 10 dev (regla del diseño, RF por regla de m(d)): R_acc = d/8 (acc media 83.93 %), R* = sqrt/2 (10/10 dentro de δ, mediana V_M/V_M(R_acc) 0.992), G* = max T=0.1 (10/10, 0.991). Las T altas bajan la mediana de V_M a 0.88-0.91 pero quedan dentro de δ en solo 4-7 de 10. En dev, G* contra R*: r entre -0.15 y +0.11 (7 de 14 unidades negativas), a entre -0.57 y +0.46 pp. Cobertura: el ρ̄ mínimo de la familia llega al de los competidores en las 14 unidades. Delta-rho (familia - frontera) entre -0.0008 y +0.0119, positivo o ~0 en todas. Salidas: runs/E005/dev_report.txt, selection_scores.txt, figures/.
- Interpretation: La grilla cubre las curvas. Con la regla de selección (una configuración para todos los datasets, primero no perder más de δ en la mayor cantidad), la familia elegida es casi RF y la diferencia de varianza con R* es ~0 en desarrollo: las reducciones de varianza de la familia vienen con pérdidas de accuracy mayores que δ en algunos datasets. El código de análisis tenía un error (RF por max_features absoluto) que el dry run no veía; corregido antes de mirar este resultado.
- Next: Que el usuario revise el diseño con este resultado y decida si congela; no cambiar la regla de selección por lo que dio en desarrollo sin una decisión explícita.

## 2026-12-06 E006 — Piloto de máximos locales (Q3) en desarrollo, mismas semillas que E005
- Hypothesis: none
- Kind: exploratory (no hypothesis; split is dev, not test; 04-design.md not frozen; no design-v* git tag)
- Split: dev
- Commit: 73c375a
- Config: experiments/configs/mechanism_dev_lm.json (sha256 c3b8db1163c3)
- Seeds: L_k: 0-19; bosque: 1000-1019; sintéticos: semillas < 10 000
- Command: `uv run python experiments/mechanism.py experiments/configs/mechanism_dev_lm.json runs/E006 --unit first-order-theorem-proving --unit phoneme --unit mfeat-zernike --unit pc4 --unit kc2 --unit twonorm --unit threenorm  (proceso A) | ... --unit pendigits --unit mfeat-fourier --unit segment --unit diabetes --unit wdbc --unit waveform --unit ringnorm  (proceso B)`
- Outputs: runs/E006/
- Status: completed
- Result: 14 dev units, 12 configs each, same seeds as E005; 0 errors. Local maxima vs flat family, Delta-rho at equal tree error (H1.2 measure): LM below flat in 7/14 units, HL -0.00024 (relative -0.6%), within seed noise (E004 rho abs SD 0.001-0.005) except ringnorm (-12.8%), threenorm (-10.2%), kc2 (-11.1%, overlap 0.57) below and wdbc (+7.3%) above. Paired config-by-config: median acc +0.01 pp, V_M +1.9%. Ringnorm: best acc 0.9414 vs 0.9288 flat (+1.3 pp; RF 0.9525, ExtraTrees 0.9588) and accuracy at high T falls much less (T=2: 0.909 vs 0.837). Output analysis/local_maxima_vs_flat.py -> runs/E006/lm_vs_flat.txt.
- Interpretation: Exploratory. On real dev datasets the local maxima filter mostly moves along the same rho-error curve as the flat draw (slightly higher rho and lower tree error at the same T); no consistent shift of the front. A clear gain appears only on ringnorm/threenorm, where many near-duplicate thresholds of weak features dominate the flat draw at high T.
- Next: Decide with the user whether H3.1 stays in the confirmatory design (metric LM-flat Delta-rho at equal tree error, top-p control) given the small expected effect; then freeze.

## 2026-12-06 E007 — Top-p matched to local maxima candidate count (Q3 control calibration)
- Hypothesis: H3.1
- Kind: exploratory (split is dev, not test; 04-design.md not frozen; H3.1 not marked confirmatory in 04-design.md; no design-v* git tag)
- Split: dev
- Commit: 795e3d1
- Seeds: 0
- Command: `cd experiments && uv run python calibrate_top_p.py --units diabetes first-order-theorem-proving kc2 mfeat-fourier mfeat-zernike pc4 pendigits phoneme segment wdbc twonorm threenorm ringnorm waveform --out ../runs/E007`
- Outputs: runs/E007/
- Status: completed
- Result: 14 dev units, L_0, 10 trees per T, max scale. Local maxima keep 17-41% of the candidates per node (median over nodes). Top-p of the flat draw holding the same number of candidates, median over nodes then over units: T=0.3 0.654 (units 0.527-0.745), T=1 0.394 (0.297-0.510), T=2 0.354 (0.246-0.461). Only candidates and gains were inspected, no errors or rho.
- Interpretation: Calibration, not a test. A fixed top-p per T is a reasonable match across datasets; rounded values 0.65, 0.4, 0.35 define the top-p control of H3.1.
- Next: Write H3.1 plan block with control configs (max, T, top_p) = (0.3, 0.65), (1, 0.4), (2, 0.35); add the control method to the runner.

## 2026-12-06 E008 — Top-p control on dev units (H3.1 coverage check)
- Hypothesis: H3.1
- Kind: exploratory (split is dev, not test; 04-design.md not frozen; no design-v* git tag)
- Split: dev
- Commit: 8f9356f
- Config: experiments/configs/mechanism_dev_topp.json (sha256 926fd472ebdd)
- Seeds: 0-19
- Command: `uv run python experiments/mechanism.py experiments/configs/mechanism_dev_topp.json runs/E008 --unit first-order-theorem-proving --unit phoneme --unit mfeat-zernike --unit pc4 --unit kc2 --unit twonorm --unit threenorm (proceso A) | ... --unit pendigits --unit mfeat-fourier --unit segment --unit diabetes --unit wdbc --unit waveform --unit ringnorm (proceso B)`
- Outputs: runs/E008/
- Status: completed
- Result: 14 dev units x 3 top-p control configs, 0 errors. Coverage: the control's rho range is narrow (e.g. pendigits 0.0071-0.0089 vs local maxima 0.0053-0.0140); shared range with the local maxima front is 8-27% of its error range, >= 10% in 12/14 units (kc2: the three points collapse to one, no overlap; twonorm 8%). H3.1 machinery run descriptively on dev (E005+E006+E008): LM-flat HL -0.00024 [-0.00144, +0.00035], 7/14 wins, p=0.27; LM-control HL +0.00028 over 12 units (ringnorm -0.00114, threenorm -0.00005, pc4 -0.00381; most real units slightly positive). Applied literally to dev, the rule would read refuted (control condition).
- Interpretation: Exploratory. The control covers the high-T zone where truncation matters and meets the 10% overlap rule in most units, so it is usable as designed. On dev data the local maxima filter is matched by a plain top-p truncation on real datasets; only ringnorm/threenorm show an advantage over the matched control.
- Next: Keep the control as planned (no grid change after seeing this); user reviews rules and freezes the design.

## 2026-12-10 E009 — RF and family on dev with validation accuracy (H1.1 per-dataset selection, 0023)
- Hypothesis: H1.1
- Kind: exploratory (split is dev, not test; 04-design.md not frozen; no design-v* git tag)
- Split: dev
- Commit: 1230d31
- Config: experiments/configs/mechanism_dev_val.json (sha256 5bb864c8fc09)
- Seeds: 0-19
- Command: `uv run python experiments/mechanism.py experiments/configs/mechanism_dev_val.json runs/E009 --unit first-order-theorem-proving --unit phoneme --unit mfeat-zernike --unit pc4 --unit kc2 --unit twonorm --unit threenorm (proceso A) | ... --unit pendigits --unit mfeat-fourier --unit segment --unit diabetes --unit wdbc --unit waveform --unit ringnorm (proceso B)`
- Outputs: runs/E009/
- Status: completed
- Result: Dev, 14 units, choice per unit by val_acc (0023). r<0 in 13/14 (HL r -13.7 %, Wilcoxon p=0.013; real units HL -13 %, p=0.002). a mixed: HL +0.04 pp (p=0.55); real +0.18 pp (p=0.31). ringnorm: r +70 %, a -2.37 pp (RF mf=1 wins). Family picks max T 0.03-1 (top_p 0.9 in 5 units); pc4 picks weight T=0.001.
- Interpretation: Exploratory. With per-unit selection the chosen family member is no longer ~RF: lower forest variance at similar accuracy in most real units. Not evidence for H1.1; only shows the rule is not degenerate on dev.
- Next: User reviews decision rules and freezes design v1.0; then confirmatory run on held-out units.

## 2026-12-10 NOTE (experiment-design)
Design frozen at v1.0 by the user after reviewing the decision rules of H1.1, H1.2 and H3.1 (tag design-v1.0). Confirmatory config: experiments/configs/mechanism_heldout.json (all seven methods, 19 held-out datasets + 4 synthetic units). Next: confirmatory run.

## 2026-12-14 E010 — Confirmatory run on held-out units (H1.1; outputs in runs/E010)
- Hypothesis: H1.1
- Kind: confirmatory
- Split: test (test touched: Confirmatory evaluation after design freeze v1.0 (user approved 2026-12-10))
- Commit: 8d74033
- Config: experiments/configs/mechanism_heldout.json (sha256 f67188b4b799)
- Seeds: L_k seeds 0-19, forest seeds 1000-1019, synthetic offset >= 10000
- Command: `uv run python experiments/mechanism.py experiments/configs/mechanism_heldout.json runs/E010 --unit optdigits --unit satimage --unit letter --unit wilt --unit steel-plates-fault --unit pc3 --unit mfeat-morphological --unit pc1 --unit ringnorm --unit vehicle --unit banknote-authentication --unit blood-transfusion-service-center  (process A) and the same with --unit spambase --unit texture --unit numerai28.6 --unit mfeat-karhunen --unit kc1 --unit analcatdata_authorship --unit qsar-biodeg --unit twonorm --unit threenorm --unit waveform --unit climate-model-simulation-crashes  (process B); analysis: uv run python analysis/compare_methods.py runs/E010/summary/*.csv`
- Outputs: runs/E010/
- Status: completed
- Result: 22 units. Wilcoxon r p=0.0427 > Holm 0.025. r HL -6.9 % [-14.9, +1.0]; a HL +0.07 pp [-0.14, +0.26]; r<0 and a>-delta jointly in 17/22. Family chosen: max T 0.03-2 (top_p 0.9 in 5), weight T=0.01 in 1.
- Verdict: inconclusive
- Interpretation: Rule applied literally: not supported (p above Holm threshold), not refuted (a CI above -0.5 pp, r CI lower bound below 0). Direction favours the family, with accuracy preserved, but the variance reduction is not established.
- Next: results-review of E010-E012; write up.

## 2026-12-14 E011 — Confirmatory run on held-out units (H1.2; outputs in runs/E010)
- Hypothesis: H1.2
- Kind: confirmatory
- Split: test (test touched: Confirmatory evaluation after design freeze v1.0 (user approved 2026-12-10))
- Commit: 8d74033
- Config: experiments/configs/mechanism_heldout.json (sha256 f67188b4b799)
- Seeds: L_k seeds 0-19, forest seeds 1000-1019, synthetic offset >= 10000
- Command: `uv run python experiments/mechanism.py experiments/configs/mechanism_heldout.json runs/E010 --unit optdigits --unit satimage --unit letter --unit wilt --unit steel-plates-fault --unit pc3 --unit mfeat-morphological --unit pc1 --unit ringnorm --unit vehicle --unit banknote-authentication --unit blood-transfusion-service-center  (process A) and the same with --unit spambase --unit texture --unit numerai28.6 --unit mfeat-karhunen --unit kc1 --unit analcatdata_authorship --unit qsar-biodeg --unit twonorm --unit threenorm --unit waveform --unit climate-model-simulation-crashes  (process B); analysis: uv run python analysis/compare_methods.py runs/E010/summary/*.csv`
- Outputs: runs/E011/
- Status: completed
- Result: 21 units with overlap (kc1 without). Wilcoxon p=1. Delta-rho HL +0.002 [+0.001, +0.004]; family below the competitor frontier in 0/21. Per competitor HL: rf -0.001, extratrees -0.001, dietterich +0.000, multinomial +0.001. Outputs in runs/E010.
- Verdict: refuted
- Interpretation: Refuted by condition 1 (CI lower bound > 0): at equal tree error the family's trees are more correlated than the best competitor's. Condition 2 also holds (Multinomial RF HL >= 0). Against RF or ExtraTrees alone the family is slightly lower (descriptive).
- Next: results-review; write up the negative result for Q1 mechanism.

## 2026-12-14 E012 — Confirmatory run on held-out units (H3.1; outputs in runs/E010)
- Hypothesis: H3.1
- Kind: confirmatory
- Split: test (test touched: Confirmatory evaluation after design freeze v1.0 (user approved 2026-12-10))
- Commit: 8d74033
- Config: experiments/configs/mechanism_heldout.json (sha256 f67188b4b799)
- Seeds: L_k seeds 0-19, forest seeds 1000-1019, synthetic offset >= 10000
- Command: `uv run python experiments/mechanism.py experiments/configs/mechanism_heldout.json runs/E010 --unit optdigits --unit satimage --unit letter --unit wilt --unit steel-plates-fault --unit pc3 --unit mfeat-morphological --unit pc1 --unit ringnorm --unit vehicle --unit banknote-authentication --unit blood-transfusion-service-center  (process A) and the same with --unit spambase --unit texture --unit numerai28.6 --unit mfeat-karhunen --unit kc1 --unit analcatdata_authorship --unit qsar-biodeg --unit twonorm --unit threenorm --unit waveform --unit climate-model-simulation-crashes  (process B); analysis: uv run python analysis/compare_methods.py runs/E010/summary/*.csv`
- Outputs: runs/E012/
- Status: completed
- Result: 19 units with overlap (without climate-model-simulation-crashes, pc1, pc3). Wilcoxon p=0.742. Delta-rho LM-flat HL +0.0003 [-0.0004, +0.0014], LM below in 8/19. LM vs top-p control HL +0.0002 (15 units). Outputs in runs/E010.
- Verdict: refuted
- Interpretation: Refuted by condition 2 only: the calibrated top-p control does as well (HL >= 0). Condition 1 does not hold. Effect sizes are near zero, consistent with dev (E006): local maxima add nothing beyond an equivalent tail cut.
- Next: results-review; report as null/refuted for Q3.

## 2026-12-14 NOTE (results-review)
Review of the confirmatory runs: docs/project/reviews/review-2026-12-14.md. 1 critical, 2 major, 7 minor. Critical: the mfeat merge in analysis/compare_methods.py mixes configurations of different datasets; with the two mfeat datasets averaged as the design says, H1.1 gives p = 0.0078 (supported) instead of the logged inconclusive (E010). User responses pending.

## 2026-12-14 E013 — Corrected re-analysis of the confirmatory run (DEV01, mfeat averaged per dataset)
- Hypothesis: H1.1
- Kind: exploratory (analysis/prompts changed since design-v1.0: analysis/compare_methods.py, analysis/local_maxima_vs_flat.py; H1.1 already has a confirmatory run)
- Split: test (test touched: Re-analysis of the existing confirmatory outputs (runs/E010) after the review fix DEV01; no new training)
- Commit: 439e2ed
- Config: experiments/configs/mechanism_heldout.json (sha256 f67188b4b799)
- Command: `uv run python analysis/compare_methods.py runs/E010/summary/*.csv; sensitivity with MERGED empty (23 units)`
- Outputs: runs/E013/
- Status: completed
- Result: Corrected code, 22 units: H1.1 p=0.0078 (< Holm 0.025), r HL -8.6 % [-15.3, -2.6], a HL +0.09 pp [-0.06, +0.29], joint wins 18 -> supported. H1.2 Delta-rho HL +0.001 [+0.001, +0.002], wins 1/21, multinomial +0.001 -> refuted. H3.1 p=0.716, HL +0.0001 [-0.0005, +0.0010], control HL -0.0002 (15 units) -> inconclusive. Sensitivity, mfeat not averaged (23 units): same three verdicts (H1.1 p=0.0056).
- Interpretation: Exploratory (deviation DEV01 decided after seeing E010-E012). Under every implementation faithful to the frozen design text, H1.1 comes out supported; the logged inconclusive is due to the merge bug. H1.2 refuted robustly. H3.1 flips between refuted and inconclusive on a control estimate of about 0.
- Next: Discuss review findings #2 and #3 with the user; write up reporting both the tagged-code and the corrected verdicts.

## 2026-12-14 NOTE E010 correction
E010 (H1.1, inconclusive) was computed with an analysis bug: the mfeat pair was merged row by row by configuration label, mixing an RF configuration that exists only in mfeat-karhunen (review-2026-12-14 #1, DEV01). The corrected re-analysis E013 (exploratory) gives supported (p = 0.0078). The confirmatory record stays E010; both are reported.

## 2026-12-14 NOTE E012 correction
With the corrected mfeat aggregation (E013), H3.1 gives inconclusive instead of refuted: the control HL changes from +0.0002 to -0.0002. The outputs of E011 and E012 are in runs/E010, not in runs/E011 and runs/E012 (review #10).

## 2026-12-15 NOTE E012 interpretation
As agreed in review-2026-12-14 #2, the interpretation of E012 ("local maxima add nothing beyond an equivalent tail cut") overstates the result: the design has no equivalence margin. The reading is "no detectable difference from the flat draw or from the matched top-p control". The verdict is refuted by the literal rule with the tagged code and inconclusive with DEV01 (E013).

## 2026-12-16 E015 — Planned exploratory analyses: tree size control (b), Kohavi-Wolpert variance, Q3 by d, dev counterpart (c)
- Hypothesis: none
- Kind: exploratory (no hypothesis; analysis/prompts changed since design-v1.0: analysis/compare_methods.py, analysis/local_maxima_vs_flat.py, analysis/secondary_analyses.py)
- Split: test (test touched: Planned exploratory analyses of the existing confirmatory outputs (runs/E010); no new training)
- Commit: 5d3e0ef
- Command: `uv run python analysis/secondary_analyses.py runs/E010; dev counterpart: compare_methods.analyze on runs/E005,E006,E008,E009 dev summaries`
- Outputs: runs/E015/
- Status: completed
- Result: Control (b): G* grows larger trees than R* in 19/23 datasets; in the 4 where smaller (qsar-biodeg, ringnorm, spambase, vehicle), r > 0. Without them, r HL -12.3 % (p<1e-5). KW 0-1 variance G*/R*: HL -3.7 % [-9.2, -0.5], lower in 16/22, p=0.025. Q3: relative dRho vs d Spearman -0.27 (p=0.24, 20 datasets); synthetic ringnorm -13.5 %, threenorm -12.1 %, as in dev (E006). Dev counterpart (14 units, family choices from E009): H1.1 supported-pattern (p=0.0067, r HL -13.7 % [-22.7, -5.4], a +0.04 pp), H1.2 refuted-pattern, H3.1 null (p=0.27, control HL +0.0003).
- Interpretation: Exploratory. The variance reduction of H1.1 is not explained by smaller trees (control b does not apply where the effect is): the family grows larger trees and still varies less. The KW 0-1 variance shows the same direction, smaller in size. Dev and held-out agree on all three hypotheses (control c). Q3 effect appears only in ringnorm and threenorm, replicated on fresh seeds; no clear trend with d.
- Next: M=500 sensitivity (E014); then write up.

## 2026-12-17 E014 — Sensitivity: M=500 on a dev subset (rho and sigma2 do not depend on M)
- Hypothesis: none
- Kind: exploratory (no hypothesis; split is dev, not test; analysis/prompts changed since design-v1.0: analysis/compare_methods.py, analysis/local_maxima_vs_flat.py)
- Split: dev
- Commit: 105b284
- Config: experiments/configs/mechanism_dev_m500.json (sha256 db9d887abf7e)
- Seeds: L_k 0-19, forest 1000-1019
- Command: `uv run python experiments/mechanism.py experiments/configs/mechanism_dev_m500.json runs/E014 --unit kc2 --unit diabetes (A) / --unit wdbc --unit twonorm (B)`
- Outputs: runs/E014/
- Status: completed
- Result: 4 dev units (kc2, wdbc, diabetes, twonorm), rf + family, M=500 vs M=100 (E009), same configs and seeds. rho: median change -2.2 % to +0.2 % per unit (range -9.5 % to +11.7 %, widest in wdbc). sigma2: median within +-0.4 % (range +-1.6 %). V_M falls 10-27 % (median per unit), as the (1-rho)sigma2/M term predicts. H1.1 r per unit at M=500: kc2 -12.5 %, wdbc -15.2 %, diabetes -50.3 %, twonorm -24.8 % (at M=100: -16.7, -22.7, -42.5, -32.7 %), a between +0.06 and +0.39 pp.
- Interpretation: Exploratory. rho and sigma2 do not depend on M, as the protocol assumes. The family's lower forest variance against RF persists at M=500 in all four units, somewhat smaller in three, since the 1/M term shrinks for both.
- Next: Write up.

## 2026-12-17 E016 — Where H1.1's variance reduction comes from: rho, sigma2 and tree error of G* vs R*
- Hypothesis: none
- Kind: exploratory (no hypothesis; analysis/prompts changed since design-v1.0: analysis/compare_methods.py, analysis/local_maxima_vs_flat.py, analysis/secondary_analyses.py)
- Split: test (test touched: Secondary metrics of H1.1 on the existing confirmatory outputs (runs/E010); no new training)
- Commit: acbb015
- Config: experiments/configs/mechanism_heldout.json (sha256 f67188b4b799)
- Seeds: L_k 0-19, forest 1000-1019
- Command: `uv run python analysis/secondary_analyses.py runs/E010`
- Outputs: runs/E016/
- Status: completed
- Result: 22 units, G* relative to R* (HL [95 % CI], units lower): V_M -8.6 % [-15.3, -2.6] (18/22); rho -18.5 % [-29.1, -4.2] (18/22); v_L -16.8 % [-24.5, -4.7] (18/22); sigma2 +2.7 % [+0.5, +6.7] (5/22); W +3.3 % [+0.9, +8.0] (6/22); tree Brier +2.1 % [+0.4, +4.6] (6/22); forest Brier +0.7 % [-1.3, +2.0] (8/22). Median rho of R* is 0.020.
- Interpretation: Exploratory (secondary metrics of H1.1). The lower forest variance of G* comes from lower correlation between trees (rho), paid with slightly worse trees (sigma2 and tree error up 2-3 %); forest Brier unchanged within its CI. This is the mechanism Q1 proposed, against RF only.
- Next: Write up.
