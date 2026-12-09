---
doc: literature
status: active
version: "0.3"
updated: 2026-12-03
---

# Literature

## Protocol
- Questions covered: Q1 (principal), Q3 (Q2 se buscó y después se descartó, 2026-12-02)
- Sources: Semantic Scholar, OpenAlex, arXiv (`scholar.py`); web para literatura gris
- Time window: sin límite (los métodos base son de 1996–2006)
- Include if: métodos de árboles o ensambles que eligen el corte de cada nodo de forma aleatoria con probabilidades que dependen de su calidad (ganancia, impureza, softmax, Boltzmann); métodos que aleatorizan la elección de cortes (Dietterich, ExtraTrees, top-k); análisis del compromiso fuerza–correlación o de sesgo-varianza en bosques; los baselines RF, ExtraTrees y Dietterich; sesgo de selección de variables con muchos umbrales (Q2); selección de atributos ponderada en RF (Q2).
- Exclude if: árboles "soft" o diferenciables (enrutamiento probabilístico de muestras, no elección aleatoria del corte); boosting sin aleatorización de cortes; regresión exclusivamente cuando el método no aplica a clasificación.
- Planned queries:
  - Q1: "randomized split selection decision tree ensemble", "split selection probability proportional to information gain", "softmax temperature split selection random forest", "Boltzmann exploration decision tree induction", "random forest strength correlation trade-off", "stochastic split selection random forest variance"
  - Q2: "variable selection bias many split points random forest", "weighted feature sampling random forest"
  - Q3: "local maxima impurity split threshold" (exploratoria; se espera poco)
- Snowball seeds: R4 (citas hacia adelante y hacia atrás), R8, R9, R12 (hacia adelante); R2 §6 (trabajo relacionado) como semilla manual

## Search log
<!-- Raw log: docs/project/literature-search.tsv (written by scholar.py --log). -->
| Date | Round | What | Hits | Kept |
|---|---|---|---|---|
| 2026-12-02 | 1 | 4 títulos aportados por el usuario (OpenAlex; Semantic Scholar con límite de pedidos, arXiv bloqueado) | 12 | 4 |
| 2026-12-02 | 1 | 8 consultas de Q1 (OpenAlex) | 63 | 7 |
| 2026-12-02 | 1 | 9 consultas de Q2, baselines y términos nuevos (GRASP, privacidad diferencial, sesgo-varianza) | 54 | 6 |
| 2026-12-02 | 2 | Citas: hacia adelante de R4, R8, R12 y R9; hacia atrás de R4 (vacío) | 95 | 3 |
| 2026-12-02 | 2 | Trabajo relacionado de R2 (§6): Ali (1995) | 1 | 1 |
| 2026-12-02 | — | Lectura: 17 referencias; texto completo en 11, resumen o fragmentos en 5, solo metadatos en 1 | 17 | 16 activas |
| 2026-12-03 | 3 | Selección de datasets (data-audit): 3 consultas puntuales (OpenAlex, arXiv; Semantic Scholar con límite de pedidos) | 15 | 3 |
| 2026-12-03 | 3 | Diseño experimental: 3 consultas de método (OpenAlex, arXiv) | 18 | 3 |

## References

### R1 — Random Forests (Breiman, 2001)
- Source ID: DOI:10.1023/A:1010933404324
- BibKey: breiman2001random
- Verified: 2026-12-02 via doi.org (BibTeX), OpenAlex y preprint del autor (texto completo). Semantic Scholar lista mal los autores; el autor es Leo Breiman.
- Relevant to: Q1, H1.1, H1.2
- Role: baseline
- Task: clasificación (y regresión) con ensambles de árboles.
- Data: 13 conjuntos UCI chicos, 3 grandes (letters, sat-images, zip-code) y 4 sintéticos (waveform, twonorm, threenorm, ringnorm).
- Method: Forest-RI: bootstrap por árbol y, en cada nodo, el mejor corte CART entre F atributos sorteados; árboles completos sin poda; ~100 árboles.
- Metrics: margen mr(X,Y); fuerza s = E mr; correlación ρ̄ entre márgenes crudos de pares de árboles (ρ̄ = var(mr)/(E sd(Θ))²); cota PE* ≤ ρ̄(1−s²)/s²; estimadores out-of-bag de s y ρ̄ (Apéndice II).
- Key results: el error de generalización converge al agregar árboles; en sonar, la fuerza se estabiliza desde F≈4 mientras la correlación sigue subiendo, así que el menor error está con F chico; conclusión: el azar tiene que buscar "baja correlación ρ manteniendo una fuerza razonable" (from full text).
- Limitations: la cota es floja (explicativa, no predictiva); ρ̄ es sobre márgenes, distinto del ρ(x) de sesgo-varianza (R16); los estimadores OOB requieren bootstrap y no sirven para ExtraTrees sin bootstrap. Se leyó el preprint de enero de 2001.
- Found via: search "Random Forests Breiman machine learning 2001" (no apareció; resuelto por DOI)

### R2 — Extremely randomized trees (Geurts et al., 2006)
- Source ID: DOI:10.1007/s10994-006-6226-1
- BibKey: geurts2006extremely
- Verified: 2026-12-02 via doi.org (BibTeX) y copia completa del PDF de la revista.
- Relevant to: Q1, H1.1, H1.2
- Role: baseline
- Task: clasificación y regresión.
- Data: 24 conjuntos (12 de clasificación, 13 sintéticos en total), solo atributos numéricos, elegidos a priori.
- Method: en cada nodo, K atributos sorteados; para cada uno, un umbral uniforme en [min, max] del nodo; se queda con el mejor de los K cortes. Sin bootstrap. Por defecto K=√n y n_min=2 en clasificación; M=100.
- Metrics: error de test; descomposición sesgo-varianza con 100 conjuntos de aprendizaje tomados de un pool y un test fijo; tamaño y tiempo.
- Key results: en clasificación, ET por defecto nunca pierde un test de significancia; todos los ensambles suben el sesgo y bajan la varianza frente a un árbol, ET es el que más baja la varianza (~95 %) y más sube el sesgo (~21 %); ajustar K casi nunca mejora al valor por defecto (22 de 24 empates); en §6 describen a Ali (1995) y a Dietterich (2000) y sugieren que, ajustando sus parámetros, "podrían alcanzar una accuracy similar" a ET (from full text).
- Limitations: no mide correlación entre árboles; ET difiere de RF en dos factores a la vez (umbral aleatorio y sin bootstrap); RF* y RS* usan el mejor K elegido a posteriori.
- Found via: search "Extremely randomized trees"

### R3 — Bagging, boosting and randomization (Dietterich, 2000)
- Source ID: DOI:10.1023/a:1007607513941
- BibKey: dietterich2000experimental
- Verified: 2026-12-02 via doi.org (BibTeX) y preprint del autor (texto completo; citas verificadas en el PDF).
- Relevant to: Q1, H1.1, H1.2
- Role: baseline
- Task: clasificación; comparación de métodos de ensamble sobre C4.5.
- Data: 33 dominios UCI; experimentos con ruido de etiquetas (0–20 %) en 9.
- Method: C4.5 aleatorizado: en cada nodo calcula los 20 mejores cortes (gain ratio no negativo) y elige uno uniformemente; cada umbral de un atributo continuo es un corte distinto (selección plana); sin bootstrap; 200 árboles.
- Metrics: error ± IC 95 %, conteos ganó/perdió/empató; diversidad con diagramas κ-error.
- Key results: frente a C4.5, aleatorizado 14–0–19, bagging 11–0–22, AdaBoost 17–0–16; aleatorizado vs bagging 6–3–24; con 20 % de ruido, bagging es el mejor. Textual: "This is a very crude randomization technique" y "An obvious next step would be to make the probability of chosing a split be proportional to the information gain of that split" (from full text).
- Limitations: la poda se eligió mirando el test; t-test de CV con error de tipo I inflado; C4.5 con gain ratio, no CART/Gini; mide diversidad con κ, no con ρ.
- Found via: search "randomized split selection decision tree ensemble"

### R4 — Multinomial random forest (Bai et al., 2022)
- Source ID: DOI:10.1016/j.patcog.2021.108331
- BibKey: bai2022multinomial
- Verified: 2026-12-02 via Semantic Scholar (metadatos y resumen) y texto completo de arXiv:1903.04003v3, que Semantic Scholar da como copia abierta; repositorio oficial del código (github.com/jiawangbai/Multinomial-Random-Forest, commit 6378b99, leído el 2026-12-02: la regla de selección coincide con el paper; ver decisión 0013). El texto de ScienceDirect no se pudo leer.
- Relevant to: Q1, H1.1, H1.2
- Role: method
- Task: clasificación con un RF consistente y con privacidad diferencial.
- Data: 22 conjuntos UCI (101 a 67 557 filas) y segmentación de imágenes aéreas.
- Method: en cada nodo, sobre todos los atributos (sin max_features): (1) se elige el atributo con softmax((B1/2)·Î), donde Î es la mejor ganancia de cada atributo normalizada min-max en el nodo; (2) se elige el umbral con softmax((B2/2)·Î(j)) sobre las ganancias de ese atributo, también normalizadas min-max. Sin bootstrap: cada árbol divide los datos en una mitad para la estructura y otra para las hojas. B1=B2=0 da cortes uniformes; B1, B2 → ∞ da el corte voraz.
- Metrics: accuracy media en 10×10-fold CV, Wilcoxon contra RF, ranking medio; accuracy de árboles individuales; barrido de B1, B2 en [0, 20].
- Key results: con B1=B2=10, ranking medio MRF 1.5 vs RF 1.8; mejor que RF en 10 de 22 conjuntos y peor en 7; la accuracy sube con B2 y se estabiliza desde 10, el efecto de B1 "no es obvio"; árboles individuales más precisos que los de RF, pero en Car eso no dio un bosque mejor y lo atribuyen a la diversidad sin medirla (from full text).
- Limitations: no mide ρ, fuerza ni varianza; la normalización min-max fija el rango de logits en [0, B/2] sin importar las diferencias reales de ganancia; sin top-k/top-p ni máximos locales; la comparación con RF está confundida (sin bootstrap, sin max_features, la mitad de los datos para la estructura); hiperparámetros sin ajustar. Es el mismo trabajo que el preprint de arXiv (Li, Bai y Li, 2019; ver R5).
- Found via: user

### R5 — [dropped] Multinomial Random Forest: Toward Consistency and Privacy-Preservation (Li et al., 2019) — mismo trabajo que R4 (preprint de arXiv 1903.04003); se cita R4
- Source ID: ARXIV:1903.04003
- Verified: 2026-12-02 via página de arXiv
- Relevant to: Q1
- Found via: user

### R6 — Data-driven multinomial random forest (Chen et al., 2024)
- Source ID: DOI:10.1186/s40537-023-00874-6
- BibKey: chen2024datadriven
- Verified: 2026-12-02 via Semantic Scholar (metadatos, J. Big Data vol. 11) y texto completo de arXiv:2211.15154; la página de Springer pide login.
- Relevant to: Q1, H1.1
- Role: method
- Task: clasificación y regresión con un RF fuertemente consistente.
- Data: 27 conjuntos UCI de clasificación y 20 de regresión.
- Method: cada fila entra al árbol con probabilidad q (Bernoulli, por defecto 1−1/e); en cada nodo se sortean √D atributos como en RF y, con probabilidad p, se toma el corte voraz; si no, el muestreo en dos etapas de R4 con softmax(B·min-max) dentro de esos atributos.
- Metrics: accuracy y MSE; desvío entre 10 repeticiones de 10-fold CV; barridos de p, q, B1, B2.
- Key results: con p=0.5, B1=B2=5, mejor que RF en la mayoría de los 27 conjuntos (p. ej. Spambase 95.18 vs 91.82) y peor en algunos (Letter 89.79 vs 96.32); B1 grande hace a los árboles "demasiado parecidos"; los resultados dependen más de B1 (atributo) que de B2 (umbral) (from full text).
- Limitations: sin tests de significancia ni ± en las tablas; varios números de RF parecen sospechosos (MFCCs 63.57 contra ~98 de los demás); no mide ρ ni fuerza; misma softmax min-max que R4, sin truncamiento.
- Found via: user

### R7 — Correlación de errores y reducción del error en ensambles de árboles (Ali y Pazzani, 1995)
- Source ID: URL:https://openalex.org/W3084873685
- BibKey: ali1995link
- Verified: 2026-12-02 via OpenAlex (metadatos). Texto completo leído el 2026-12-09: PDF escaneado de eScholarship (https://escholarship.org/uc/item/9k55v622), UCI ICS Technical Report 95-38, 5 de septiembre de 1995, leído como imagen página por página (§1–§5.1).
- Relevant to: Q1, H1.2
- Role: method
- Task: ensambles de árboles de decisión; relación entre correlación de errores y reducción del error.
- Data: 29 datasets de 21 dominios de UCI (LED con atributos irrelevantes y ruido, tic-tac-toe, KRK y KRKP, DNA promoters, splice, mushroom, hypothyroid, breast cancer, voting, wine, iris, soybean, horse-colic, hepatitis, lymph, audiology, diabetes, heart, primary-tumor). 30 particiones 2/3–1/3 por dataset (leave-one-out en DNA promoters) (from full text, §5).
- Method: ID3 sin poda, con lookahead de un paso sobre la entropía. "We consider all decision tree splits whose resultant entropy is within some factor β of the entropy of the split with the lowest entropy. For our experiments, we set this factor to 1.25. The probability of choosing a split from this set is proportional to 1/Entropy" (§3). La entropía usa la corrección de Laplace para no valer cero. Ensambles de 11 árboles combinados por voto uniforme, suma de distribuciones, verosimilitud o combinación bayesiana (§4) (from full text).
- Metrics: error ratio E_r = E_e/E_s (ensamble sobre árbol único) y φ_e, la probabilidad media, sobre pares de árboles, de cometer el mismo error en el test (ec. 1); φ* es el valor que tendría si los errores fueran independientes (ec. 2) (from full text, §2).
- Key results: con 11 árboles y voto uniforme, el error baja significativamente en el 72 % de los datasets y no cambia en el resto. En los 19 con reducción significativa, φ_e explica el 60 % de la varianza de E_r (r² = 0.60). Las mayores reducciones aparecen en dominios con muchos empates de ganancia. Los errores "negativamente correlacionados" (φ_e < φ*) darían menos error que los independientes (from full text, abstract, §1 y §5.1).
- Limitations: un solo valor de β (1.25), sin estudiar su efecto. No compara contra otros métodos de aleatorización ni mide varianza. La correlación se mide en el test. La descripción de R2 §6 ("probability proportional to its score, among the tests which have a score greater than (1−β)S*", β = 0.75) no coincide con el texto: el umbral es multiplicativo sobre la entropía resultante, no sobre la ganancia, y la probabilidad es ∝ 1/entropía, no ∝ ganancia. Es un muestreo casi uniforme dentro de una banda del mejor corte: no pondera por cuánto mejor es un corte en ganancia, que es la diferencia con nuestra familia.
- Found via: refs of R2 (§6, trabajo relacionado)

### R8 — Spectrum of Variable-Random Trees (Liu et al., 2008)
- Source ID: DOI:10.1613/jair.2470
- BibKey: liu2008spectrum
- Verified: 2026-12-02 via Semantic Scholar y PDF abierto de JAIR (texto completo).
- Relevant to: Q1, H1.2
- Role: method
- Task: clasificación; el continuo entre árboles deterministas y completamente aleatorios.
- Data: 45 conjuntos UCI y conceptos sintéticos 2-D.
- Method: en cada nodo, con probabilidad α el mejor corte de C4.5; si no, un atributo uniforme con un umbral aleatorio. "Coalescence": 100 árboles con α entre 0 y 0.495.
- Metrics: error de 10-fold CV, Friedman con post-hoc; **curvas de fuerza vs correlación** al variar α (estimadores de Buttrey y Kobayashi, 2003).
- Key results: pasar de α=1 a 0.5 baja el error medio de 20.6 % a 16.0 %; para α ≤ 0.5 la fuerza sube rápido y la correlación casi no se mueve, para α > 0.5 la correlación sube fuerte; error medio sobre 45 conjuntos: Coalescence 15.6, RF 15.6, Max-Diverse 16.8 (from full text).
- Limitations: azar ciego a la ganancia (mezcla de voraz y uniforme); C4.5, no CART; una sola 10-fold CV. Es la plantilla metodológica de las curvas de H1.2.
- Found via: user

### R9 — GRASP Forest (Díez-Pastor et al., 2011)
- Source ID: DOI:10.1007/978-3-642-21557-5_9
- BibKey: diezpastor2011grasp
- Verified: 2026-12-02 via Semantic Scholar y repositorio de la Universidad de Burgos (metadatos); método solo desde fragmentos del resumen en buscadores.
- Relevant to: Q1, H1.2
- Role: method
- Task: clasificación con ensambles de árboles.
- Data: no establecido.
- Method: usa la metaheurística GRASP: en cada nodo considera todos los atributos y elige el atributo al azar dentro de una lista restringida de buenos candidatos; también elige así el umbral (from abstract, por fragmentos).
- Metrics: accuracy y rankings medios.
- Key results: "muy competitivo" con Bagging, RF, Random Subspaces, AdaBoost y MultiBoost (from abstract, por fragmentos).
- Limitations: no se leyó el texto ni el resumen completo. Falta confirmar la regla de la lista restringida (en GRASP suele ser un umbral relativo al mejor, controlado por α) y si dentro de la lista la elección es uniforme.
- Found via: search "randomized split selection decision tree ensemble"

### R10 — GRASP con azar "recocido" (Díez-Pastor et al., 2014)
- Source ID: DOI:10.1016/j.inffus.2014.01.009
- BibKey: diezpastor2014tree
- Verified: 2026-12-02 via OpenAlex, Semantic Scholar y repositorio de la Universidad de Burgos (metadatos); método solo desde fragmentos del resumen.
- Relevant to: Q1, H1.2
- Role: method
- Task: clasificación con ensambles de árboles.
- Data: 62 conjuntos UCI, 5×2 CV (from abstract, por fragmentos).
- Method: G-Forest (R9) y GAR-Forest, donde el azar es máximo en la raíz y decrece hacia las hojas según la fracción de instancias que llegan al nodo, con un exponente τ (from abstract, por fragmentos).
- Metrics: accuracy.
- Key results: G-Forest y GAR-Forest superan a Bagging, AdaBoost, MultiBoost, RF y Random Subspaces (from abstract, por fragmentos).
- Limitations: no se leyó el texto. Antecedente de una temperatura que depende del tamaño del nodo.
- Found via: cites of R9

### R11 — Árboles de decisión con privacidad diferencial: revisión (Fletcher e Islam, 2019)
- Source ID: DOI:10.1145/3337064
- BibKey: fletcher2019decision
- Verified: 2026-12-02 via doi.org (BibTeX) y HTML de arXiv:1611.01919v2 (pre-print aceptado).
- Relevant to: Q1
- Role: background
- Task: revisión de árboles y bosques con privacidad diferencial.
- Data: revisión; comparaciones en 7 conjuntos UCI.
- Method: el mecanismo exponencial elige z con probabilidad ∝ exp(ε·u/(2Δu)), o sea un softmax sobre la calidad del corte con temperatura 2Δu/ε; Friedman y Schuster (2010) lo aplican en cada nodo al atributo (y a un rango de valores), con el umbral uniforme dentro del rango.
- Metrics: accuracy en función del presupuesto de privacidad ε.
- Key results: en sus comparaciones, los bosques con cortes aleatorios superan a los árboles voraces con mecanismo exponencial con ε=1 (from full text).
- Limitations: la temperatura la fija la privacidad, no se ajusta por accuracy ni diversidad; no mide ρ ni fuerza; sin truncamiento.
- Found via: search "differentially private decision tree exponential mechanism split"

### R12 — Random Forests with Stochastic Induction of Decision Trees (Tsipouras et al., 2018)
- Source ID: DOI:10.1109/ictai.2018.00087
- BibKey: tsipouras2018random
- Verified: 2026-12-02 via Semantic Scholar (metadatos y resumen); texto completo no disponible.
- Relevant to: Q1, H1.1
- Role: method
- Task: clasificación con un ensamble ("Stochastic Forest").
- Data: 33 conjuntos de clasificación (from abstract).
- Method: cada árbol se induce con un proceso estocástico que asigna una probabilidad a la elección del atributo en cada nodo, "diseñado para crear árboles fuertes e independientes" (from abstract); no se sabe cómo se calcula la probabilidad.
- Metrics: accuracy, sensibilidad y precisión medias.
- Key results: los mejores resultados globales frente a RF, Random Subspace y C4.5 (from abstract).
- Limitations: sin texto completo; puede estar muy cerca de Q1 o no. Hay que conseguirlo.
- Found via: search "stochastic split selection random forest"

### R13 — Unbiased split selection based on the Gini Index (Strobl et al., 2007)
- Source ID: DOI:10.1016/j.csda.2006.12.030
- BibKey: strobl2007unbiased
- Verified: 2026-12-02 via Crossref y preprint SFB 386 (texto completo).
- Relevant to: Q1, Q3
- Role: background
- Task: sesgo en la selección de variables de los árboles de clasificación.
- Data: simulaciones (respuesta binaria, 5 predictores continuos, N=100, faltantes MCAR) y un conjunto veterinario.
- Method: descompone el sesgo de la ganancia Gini en sesgo de estimación, varianza y comparaciones múltiples sobre los umbrales; propone el p-valor de la ganancia máxima como criterio insesgado.
- Metrics: frecuencia de selección de cada variable.
- Key results: con cortes binarios, las comparaciones múltiples dan "preferencia por variables con muchas particiones posibles"; el sesgo de estimación favorece a las variables con pocas observaciones (from full text, preprint).
- Limitations: respuesta binaria y predictores continuos; trata de cuál variable gana con la mejor ganancia, no del muestreo proporcional. Respalda la preocupación de Q2: el sorteo plano favorece a los atributos con muchos umbrales.
- Found via: search "split selection probability proportional to information gain"

### R14 — Random feature weights for decision tree ensembles (Maudes et al., 2012)
- Source ID: DOI:10.1016/j.inffus.2010.11.004
- BibKey: maudes2012random
- Verified: 2026-12-02 via Semantic Scholar y Crossref (solo metadatos; no se leyó resumen ni texto).
- Relevant to: Q1
- Role: background
- Task: clasificación con ensambles de árboles.
- Data: desconocido.
- Method: según fragmentos de buscadores no verificados, cada árbol recibe pesos aleatorios por atributo que modifican la función de mérito.
- Metrics: desconocido.
- Key results: desconocido.
- Limitations: no se pudo leer; no citar nada más allá de "pondera los atributos al azar en la función de mérito" hasta conseguir el texto.
- Found via: cites of R9

### R15 — Randomization Can Reduce Both Bias and Variance (Liu y Mazumder, 2024)
- Source ID: ARXIV:2402.12668
- BibKey: liu2024randomization
- Verified: 2026-12-02 via página de arXiv y PDF v4 (publicado en JMLR 26, 2025).
- Relevant to: Q1, H1.1
- Role: counterpoint
- Task: sobre todo regresión; por qué RF le gana a bagging.
- Data: generadores sintéticos con "patrones ocultos" y California Housing.
- Method: compara bagging (mtry=1) con RF (mtry<1); descomposición sesgo-varianza por Monte Carlo (Domingos, 2000) con 500 repeticiones.
- Metrics: MSE de test, sesgo², varianza, grados de libertad efectivos.
- Key results: cuando hay patrones que bagging no ve, RF "reduce el sesgo junto con la varianza" (from abstract); en Hidden2D con SNR=6, sesgo² 0.00235 y varianza 0.00493 de RF contra 0.00525 y 0.00838 de bagging (from full text).
- Limitations: regresión y MSE, mayormente sintético; sin correlación entre árboles. Para H1.1: no suponer que la ganancia viene solo de la varianza; reportar también el sesgo.
- Found via: search "bias variance decomposition random forest correlation trees"

### R16 — Understanding Random Forests (Louppe, 2014)
- Source ID: ARXIV:1407.7502
- BibKey: louppe2014understanding
- Verified: 2026-12-02 via PDF de arXiv v3 (secciones 4.2.1–4.2.3) y Semantic Scholar.
- Relevant to: Q1, H1.1
- Role: metric
- Task: teoría de la descomposición sesgo-varianza de ensambles aleatorizados.
- Data: no aplica.
- Method: modelos φ_{L,θ} que dependen del conjunto de entrenamiento L y de la semilla θ; ρ(x) es la correlación entre dos modelos entrenados con el mismo L y semillas independientes.
- Metrics: sesgo²(x), var(x), ρ(x).
- Key results: Teorema 4.3: var(x) = ρ(x)σ²(x) + (1−ρ(x))σ²(x)/M; ρ(x) = V_L{E_{θ|L}φ} / [V_L{E_{θ|L}φ} + E_L{V_{θ|L}φ}] (ec. 4.31), la fracción de la varianza que se debe al conjunto de entrenamiento (from full text).
- Limitations: teoría para pérdida cuadrática; ρ(x) puntual y condicional a un L común, distinto del ρ̄ de Breiman (R1); requiere muchos conjuntos de entrenamiento para estimarlo.
- Found via: search "softmax split selection random forest"

### R17 — On the Robust Splitting Criterion of Random Forest (Yang et al., 2019)
- Source ID: DOI:10.1109/icdm.2019.00184
- BibKey: yang2019robust
- Verified: 2026-12-02 via Semantic Scholar y PDF de los autores (texto completo).
- Relevant to: Q1
- Role: background
- Task: clasificación binaria con ruido de etiquetas.
- Data: 32 conjuntos de LIBSVM binarizados.
- Method: nuevo criterio ("pairwise gain"); la elección del corte sigue siendo el argmax y el RF mantiene bootstrap y √d atributos.
- Metrics: accuracy (10×5-fold CV, t pareado), hojas, profundidad, tiempo.
- Key results: con ruido asimétrico, el RF con pairwise gain supera a los de Gini y ganancia de información (from full text).
- Limitations: no aleatoriza la elección del corte; solo recuerda que la función de ganancia cambia la forma de p ∝ gain^α.
- Found via: user

### R18 — OpenML Benchmarking Suites (Bischl et al., 2021)
- Source ID: DOI:10.48550/arxiv.1708.03731
- BibKey: bischl2017openml
- Verified: 2026-12-03 via OpenAlex y arXiv (texto completo, v3 del 22-11-2021).
- Relevant to: Q1
- Role: dataset
- Task: suite de 72 tareas de clasificación tabular (OpenML-CC18, estudio 99).
- Data: datasets de OpenML verificados y con licencia pública hasta mediados de 2018.
- Method: criterios fijos de inclusión: 500 a 100 000 filas, menos de 5000 atributos después de one-hot, clase minoritaria de al menos 20 casos; se excluyen datasets artificiales, subconjuntos de otros, con el objetivo transformado, sin fuente, que se clasifican perfecto con un stump o con 100 % de un árbol en 10-fold.
- Metrics: no aplica (es una suite).
- Key results: los autores reconocen errores de su selección: sick tiene clases fusionadas, electricity tiene atributos temporales, balance-scale es artificial y mnist_784 requiere agrupar por escritor (from full text).
- Limitations: los errores reconocidos no se corrigieron en el estudio 99; los aplicamos nosotros como exclusiones (`docs/project/03-data.md`).
- Found via: search

### R19 — Why do tree-based models still outperform deep learning on tabular data? (Grinsztajn et al., 2022)
- Source ID: DOI:10.48550/arxiv.2207.08815
- BibKey: grinsztajn2022why
- Verified: 2026-12-03 via OpenAlex y arXiv (texto completo, v1 del 18-07-2022; la versión de NeurIPS 2022 tiene el título "…on Typical Tabular Data?").
- Relevant to: Q1
- Role: dataset
- Task: benchmark de datos tabulares medianos (clasificación y regresión).
- Data: 45 datasets elegidos con criterios fijos.
- Method: criterios de selección: atributos heterogéneos (no imágenes ni señales), d/n < 1/10, datos documentados, i.i.d. (sin series temporales), al menos 4 atributos y 3000 filas, no demasiado fáciles (regresión logística a menos de 5 % de los mejores modelos), no deterministas (juegos como el ajedrez); entrenamiento truncado a 10 000 filas y sin datos faltantes.
- Metrics: accuracy normalizada, búsqueda aleatoria de hiperparámetros.
- Key results: tomamos solo sus criterios de selección (from full text).
- Limitations: el criterio "no demasiado fácil" se aplica mirando el score de modelos; no lo usamos porque sería elegir datasets mirando resultados.
- Found via: search

### R20 — Arcing classifier (Breiman, 1998)
- Source ID: DOI:10.1214/aos/1024691079
- BibKey: breiman1998arcing
- Verified: 2026-12-03 via OpenAlex (metadatos de la versión publicada); el texto leído es el reporte técnico 460 de Berkeley, "Bias, variance, and arcing classifiers" (abril de 1996), que es el preprint.
- Relevant to: Q1
- Role: dataset
- Task: clasificación; descomposición sesgo-varianza de CART, bagging y arcing.
- Data: generadores sintéticos waveform, twonorm, threenorm y ringnorm (20 o 21 atributos), entrenamiento de 300 casos.
- Method: twonorm: dos normales de covarianza identidad con medias ±(a, …, a), a = 2/√20; threenorm: la clase 1 es una mezcla de dos normales con medias ±(a, …, a) y la clase 2 una normal con media (a, −a, a, −a, …), a = 2/√20; ringnorm: la clase 1 es normal de media 0 y covarianza 4·I, la clase 2 de covarianza I y media (a, …, a), a = 1/√20; waveform: la del libro de CART, con el código del repositorio UCI. Clases equiprobables.
- Metrics: sesgo, varianza y error (Monte Carlo).
- Key results: errores de Bayes 13.2 % (waveform), 2.3 % (twonorm), 10.5 % (threenorm), 1.3 % (ringnorm); CART tiene sesgo bajo y varianza alta en los cuatro (from full text, TR 460).
- Limitations: las definiciones se leyeron en el preprint, no en la versión publicada; antes de implementarlas en la fase 4, contrastarlas con el código de waveform de UCI.
- Found via: search

### R21 — Bias plus variance decomposition for zero-one loss functions (Kohavi y Wolpert, 1996)
- Source ID: URL:https://openalex.org/W1516193414
- BibKey: kohavi1996bias
- Verified: 2026-12-03 via OpenAlex (metadatos) y PDF de los autores (texto completo, versión "To appear in ICML 1996").
- Relevant to: Q1, H1.1
- Role: method
- Task: descomposición sesgo-varianza para pérdida 0-1.
- Data: datasets de UCI.
- Method: para estimar los términos, se toma un pool D de tamaño 2m y se sacan N conjuntos de entrenamiento de tamaño m, uniformes y sin reposición; los términos se estiman sobre un conjunto de evaluación aparte. Muestran que la pérdida 0-1 esperada es la mitad de la cuadrática sobre los indicadores de clase.
- Metrics: sesgo², varianza y ruido para 0-1.
- Key results: usamos su protocolo de pool 2m (from full text).
- Limitations: los conjuntos de entrenamiento se solapan (comparten la mitad en promedio), así que la varianza medida es condicional al pool.
- Found via: search

### R22 — Statistical Comparisons of Classifiers over Multiple Data Sets (Demšar, 2006)
- Source ID: URL:https://openalex.org/W1565746575
- BibKey: demsar2006statistical
- Verified: 2026-12-03 via OpenAlex (metadatos) y PDF de JMLR (texto completo).
- Relevant to: Q1
- Role: method
- Task: comparar clasificadores en varios datasets.
- Data: no aplica (análisis de tests).
- Method: la unidad es el dataset; recomienda el test de rangos con signo de Wilcoxon para dos clasificadores y Friedman con post-hoc para varios.
- Metrics: no aplica.
- Key results: recomienda Wilcoxon salvo que se cumplan los supuestos del t-test (from full text).
- Limitations: el post-hoc por rangos medios que propone para varios métodos tiene los problemas de R23.
- Found via: search

### R23 — Should we really use post-hoc tests based on mean-ranks? (Benavoli et al., 2016)
- Source ID: DOI:10.48550/arxiv.1505.02288
- BibKey: benavoli2016should
- Verified: 2026-12-03 via OpenAlex, arXiv y Semantic Scholar (texto completo, v1).
- Relevant to: Q1
- Role: method
- Task: comparaciones múltiples entre clasificadores en varios datasets.
- Data: no aplica.
- Method: muestra que con el post-hoc por rangos medios la decisión entre dos métodos depende de qué otros métodos se incluyen.
- Metrics: no aplica.
- Key results: recomienda comparar de a pares con Wilcoxon o el test de signos y corregir por multiplicidad (from full text).
- Limitations: ninguna para nuestro uso.
- Found via: search

## Synthesis

### Q1
- **Lo estándar.** RF (R1) mete azar con bootstrap y `max_features`; ExtraTrees (R2) con umbrales aleatorios y sin bootstrap; Dietterich (R3) eligiendo uniforme entre los 20 mejores cortes. El marco común es el compromiso de Breiman entre fuerza y correlación (R1) y la descomposición `var = ρσ² + (1−ρ)σ²/M` (R16). R8 ya trazó curvas de fuerza vs correlación al variar un parámetro de azar, y es la plantilla de H1.2.
- **El muestreo de cortes ponderado por ganancia ya existe, en varias formas:**
  - Ali y Pazzani (1995, R7): entre los cortes cuya entropía resultante es ≤ 1.25 veces la del mejor, elige con probabilidad ∝ 1/entropía. Es un truncamiento relativo al mejor, parecido a min-p, con una ponderación casi plana dentro de la banda. R2 lo describe como proporcional a la ganancia; el texto (leído el 2026-12-09) dice otra cosa.
  - Multinomial RF (R4, R6): softmax sobre la ganancia normalizada min-max en cada nodo, en dos etapas (atributo y después umbral); R6 lo combina con bootstrap y √D atributos.
  - El mecanismo exponencial de privacidad diferencial (R11): softmax sobre la calidad del corte, con la temperatura fijada por la privacidad.
  - GRASP Forest (R9, R10): elección al azar dentro de una lista restringida de cortes buenos, con un azar que decrece con el tamaño del nodo en R10.
  - Dietterich (R3) lo propuso textualmente como "an obvious next step".
- **Lo que nadie hizo (el hueco).** Ninguna referencia leída: (a) mide `ρ`, la fuerza o la varianza del bosque para el muestreo ponderado por ganancia (R4 y R6 solo reportan accuracy; R4 se pregunta por la diversidad sin medirla); (b) compara contra RF, ExtraTrees y Dietterich en igualdad de condiciones (R4 compara sin bootstrap ni `max_features`); (c) usa temperatura sobre la ganancia cruda o `gain^α` con α ≠ 1, ni top-k o top-p como en los LLM; (d) traza la curva error vs `ρ` de esta familia contra las de los baselines.
- **Baselines a adoptar:** RF (R1) con `max_features="sqrt"`; ExtraTrees (R2) con K=√d, n_min=2, sin bootstrap, y una variante con bootstrap para separar los dos factores; Dietterich top-20 uniforme (R3) reimplementado sobre nuestro splitter con Gini; Multinomial RF (R4/R6) como baseline adicional, porque es el antecedente publicado más cercano; Ali y Pazzani (R7) no cae exactamente en nuestra familia: pondera por 1/entropía resultante, no por ganancia; queda como antecedente, sin baseline propio.
- **Métricas a adoptar:** fuerza y ρ̄ de Breiman con estimadores OOB (R1) para las curvas de H1.2, y ρ(x), sesgo² y varianza de Louppe (R16) para H1.1, con el protocolo de R2 (muchos conjuntos de entrenamiento y un test fijo). Reportar el sesgo además de la varianza (R15).
- **Sugerencias para research-framing (no se editaron las preguntas):**
  1. **Aplicado el 2026-12-02 (Multinomial RF en H1.2).** El aporte de Q1 no puede ser "muestrear según la ganancia", que ya existe (R4, R6, R7, R11). Lo nuevo es el análisis del compromiso `ρ`–fuerza y la familia con temperatura y truncamiento. Conviene que H1.2 nombre a Multinomial RF (y a Ali, si se consigue) entre los métodos a superar, o que se agregue una hipótesis que lo compare.
  2. Q2 (dos etapas) ya está implementado en R4/R6 con softmax min-max: Q2 deja de ser una idea nueva y pasa a ser una comparación con un método existente. **Aplicado el 2026-12-02:** Q2 descartada y Multinomial RF sumado a Q1/H1.2.
  3. Q3 (máximos locales) no tiene antecedentes en lo encontrado.
  4. R2 ya observó que el mejor nivel de azar para el error de clasificación es mayor que para el error de las probabilidades: conviene fijar en el diseño cuál de los dos errores define "igual accuracy".

## Coverage gaps
- **Máximos locales de la ganancia (Q3):** "local maxima impurity split threshold" devolvió solo resultados de física; no apareció nada relacionado.
- **Top-k / top-p / temperatura aplicados a cortes:** "softmax temperature split selection random forest" y "Boltzmann decision tree induction split" no devolvieron métodos con truncamiento tipo LLM; lo más cercano es el umbral relativo de Ali (R7) y la lista restringida de GRASP (R9).
- **Textos no leídos que importan:** Ali (1995, R7), Tsipouras et al. (2018, R12), los dos de GRASP (R9, R10) y Maudes et al. (2012, R14). Springer, ScienceDirect, IEEE y eScholarship no se pudieron leer automáticamente. También quedó sin leer Ali y Pazzani (1996), "Error reduction through learning multiple descriptions" (DOI:10.1007/bf00058611), que podría usar la misma selección estocástica.
- **Fuentes:** Semantic Scholar limitó los pedidos al principio y arXiv rechazó las consultas del script; la mayor parte de la búsqueda fue en OpenAlex. Repetir las consultas en Semantic Scholar con una API key podría sumar resultados.

## Deviations
