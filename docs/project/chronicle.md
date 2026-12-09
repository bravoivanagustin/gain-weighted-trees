# Chronicle

## 2026-12-02

### Decisión — Del framing a la spec de la fase 2: preguntas congeladas, Multinomial RF como comparación y familia definida (softmax sobre g/g_max).
- Actions:
  - Suite de investigación adoptada: brief, preguntas y literatura (16 referencias).
  - Q2 descartada porque Multinomial RF ya implementa el sorteo en dos etapas; pasa a ser comparación en Q1/H1.2.
  - Preguntas congeladas en v1.0.
  - Preguntas abiertas de diseño 1–5 resueltas en las decisiones 0008–0011.
  - Spec 02 escrita, con T obligatoria y piloto de calibración planeado.
- Follow-ups:
  - [x] Revisar la spec 02.
  - [x] M1: GainWeightedSelector.
  - [x] Piloto de calibración de T después del M1.
  - [ ] Conseguir el texto de Ali & Pazzani 1995 (R7).
  - [x] Elegir datasets con criterio fijo (data-audit) antes de la fase 3.
- Refs: Q1, Q2, Q3, H1.2, R4, R6, R7, D0008, D0009, D0010, D0011

### Idea — Que T crezca con la profundidad, para no ir perdiendo candidatos en los nodos de abajo.
- Context: El piloto E001 mostró que con la escala principal (g/g_max) los candidatos efectivos caen mucho con la profundidad. No me gusta la idea de ir perdiendo candidatos.
- Actions:
  - Se discutió: la escala secundaria (weight_fraction·g) ya funciona como una T que crece a medida que el nodo se achica (por tamaño del nodo, no por profundidad), y en E001 mantiene casi uniformes los nodos profundos.
  - Se decidió no declarar una tercera variante: sumaría una perilla y pesa en contra de la comparación con igual presupuesto de ajuste (explicación (a) de H1.1).
- Follow-ups:
  - [ ] Si la escala por peso del nodo gana en la fase 4, explorar T por profundidad (p. ej. T₀·(1+depth)^γ) como análisis exploratorio.
- Refs: E001, H1.1, D0008

## 2026-12-03

### Decisión — Fase 2 terminada: los tres selectores, el diagnóstico por nodo y el benchmark, contrastados con las fuentes originales.
- Context: Antes del M2 me preocupaba no comernos nada de las implementaciones de Dietterich y Multinomial RF, así que se contrastó la spec con el preprint de Dietterich y con el código oficial de MRF.
- Actions:
  - Decisión 0013: Dietterich solo sortea entre cortes con ganancia positiva (el original admite gain ratio 0); MRF igual al código oficial salvo con todas las ganancias nulas y una tolerancia de redondeo.
  - M2: DietterichSelector y MultinomialSelector; M3: n_candidates y n_feature_candidates por nodo (contados antes del filtro de 0012, como pide 0009); M4: benchmark y README.
  - Decisión 0014: el costo del selector se mide sobre el mismo árbol; el objetivo original comparaba árboles de distinto tamaño (con T=1 el árbol tiene 7× más nodos). Sobrecosto 1.10×, objetivo < 1.5×.
  - Cada hito revisado con /code-review; CI en verde; roadmap, CLAUDE.md y STATUS actualizados.
- Follow-ups:
  - [x] Data-audit: ver qué datasets y particiones usan los papers del área antes de elegir los nuestros.
  - [x] Spec 03: bosque, con el control T = 0 reproduce a RF.
- Refs: R3, R4, R6, D0009, D0012, D0013, D0014
