---
doc: data
status: active
version: "0.2"
updated: 2026-12-03
outcome_analysis: unlocked   # preguntas congeladas (v1.0) y lista congelada en data/manifest.json
---

# Data

El porqué de los criterios está en [`docs/decisions/0015`](../decisions/0015-datasets-y-apartados.md). Acá va qué datos son, qué se encontró en ellos y cómo regenerar todo.

## Datasets

### OpenML-CC18, filtrado (29 datasets)
- Path / location: OpenML, descargados con `sklearn.datasets.fetch_openml` a `data/openml/` (fuera de git).
- Version / snapshot: metadatos del estudio 99 bajados el 2026-12-03 a `docs/project/data-reports/openml-cc18-metadata.json`. La versión de cada dataset está en `experiments/datasets.csv`.
- SHA-256: uno por dataset, sobre los arrays tal como los leen los experimentos (`X` en float32, `y` codificada), en `experiments/datasets.csv`.
- Provenance: la suite OpenML-CC18 (R18); cada dataset cita su fuente original (UCI, KEEL, NASA MDP, ELENA, Kaggle) en su página de OpenML.
- License / terms: "Public" en OpenML para los 29. Ninguno tiene datos personales identificables; diabetes, wdbc y blood-transfusion son datos médicos o de donantes anonimizados.
- Size: entre 522 y 96 320 filas, y entre 4 y 76 atributos; de 2 a 26 clases.
- Unit of observation: una fila es un caso (un dígito, un píxel de una imagen satelital, un módulo de software, un paciente…).
- Schema: solo atributos numéricos; perfil en `data-reports/profile.md`.
- Labels: las de cada fuente; no hay información de acuerdo entre anotadores.
- Known issues from the source: R18 reconoce errores en cuatro datasets de la suite; los cuatro quedan fuera, por los filtros o por exclusión explícita.
- Relevant to: Q1 (H1.1, H1.2), Q3 (H3.1).

Lista completa, con grupo, partición y hash: `experiments/datasets.csv`.

| | Desarrollo (10) | Apartados (19) |
|---|---|---|
| **A** (≥ 5000 filas, también van a B) | pendigits, first-order-theorem-proving, phoneme | letter, optdigits, satimage, numerai28.6, texture |
| **B** (solo validación cruzada) | mfeat-fourier, mfeat-zernike, diabetes, pc4, kc2, wdbc, segment | mfeat-karhunen, mfeat-morphological, spambase, vehicle, analcatdata_authorship, pc3, kc1, pc1, banknote-authentication, blood-transfusion-service-center, qsar-biodeg, steel-plates-fault, wilt, climate-model-simulation-crashes |

### Generadores sintéticos (grupo A)
- Path / location: a implementar en la fase 4 a partir de R20. No hay archivos: se generan con semilla.
- Version / snapshot: las definiciones del reporte técnico 460 de Breiman (1996), preprint de R20.
- SHA-256: no aplica.
- Provenance: twonorm, threenorm y ringnorm (definidos en R20); waveform (libro de CART, código en el repositorio UCI).
- License / terms: no aplica.
- Size: ilimitado; R20 y R1 entrenan con 300 casos.
- Unit of observation: un punto sorteado de la distribución de su clase; clases equiprobables.
- Schema: 20 atributos normales (21 en waveform).
- Labels: la clase de la que se sorteó el punto; el error de Bayes es conocido (R20).
- Known issues from the source: las definiciones se leyeron en el preprint. waveform no está escrito en R20; hay que tomarlo del código de UCI.
- Relevant to: Q1 (H1.1, H1.2).

## Splits
- Split unit: **el dataset** (0015). El protocolo de medición dentro de cada dataset es uno solo para todos ([0016](../decisions/0016-protocolo-de-medicion-y-rho.md)); los grupos A y B de la tabla quedan como dato descriptivo. La afirmación de H1.1 es sobre datasets nuevos, así que se apartan datasets enteros. Dentro de cada dataset, las particiones de filas (folds de B, pool y test de A) son del diseño experimental.
- Train / dev / test: 10 datasets de desarrollo y 19 apartados, por sorteo estratificado por grupo con semilla 20261203 (`experiments/datasets.py select`). Los sintéticos usan rangos de semillas disjuntos para desarrollo y evaluación, que fija el diseño.
- Test frozen: 2026-12-03, entrada `datasets` de `data/manifest.json` (hash de `experiments/datasets.csv`, que a su vez tiene el hash de cada dataset). Verificar con `data_checks.py verify` y, por dataset, con `experiments/datasets.py load`.

No hay filas compartidas entre desarrollo y apartados, porque son datasets distintos. Las cuatro versiones de mfeat (fourier, zernike, karhunen, morphological) describen los **mismos 2000 dígitos** con atributos distintos, y quedaron dos de cada lado (F06).

## Findings

### F01 — Cinco datasets tienen muchas filas repetidas, algunas con clases distintas
- Kind: blind
- Evidence: filas cuya X repite otra / filas cuya X aparece con más de una clase: kc1 43 % / 12 %, blood-transfusion 33 % / 27 %, kc2 29 % / 23 %, pc1 15 % / 1 %, mfeat-morphological 6 % / 11 %. También repiten, sin conflicto de clases, first-order-theorem-proving (10 %), segment (10 %), spambase (9 %), pc3 y pc4 (8 %) y letter (7 %). Ver `data-reports/profile.md`.
- Implication: en validación cruzada por filas, una copia puede quedar en entrenamiento y otra en test, y eso sube la accuracy de todos los métodos por igual. Las X con clases distintas ponen un piso de error que ningún método baja (H1.1: "igual accuracy" se compara contra ese piso compartido). → Se usan tal cual (0015). El diseño decide si el test del protocolo A excluye las X que están en el pool (afecta a letter y first-order).

### F02 — La cantidad de umbrales por atributo varía más de 100× entre datasets
- Kind: blind
- Evidence: mediana de valores distintos por atributo: 16–17 en letter y optdigits (enteros), 23 en analcatdata_authorship, 33 en blood-transfusion; más de 1900 en mfeat-fourier, mfeat-karhunen y mfeat-zernike, y más de 4600 en wilt y phoneme.
- Implication: el sorteo plano (0009) sortea entre muchos más candidatos donde hay atributos continuos, y Q3 (máximos locales) debería importar más ahí. → Registrar `tree_.n_candidates` por dataset, para poder explicar diferencias entre datasets sin elegirlos después.

### F03 — Seis datasets tienen la clase minoritaria por debajo del 10 %
- Kind: blind
- Evidence: steel-plates-fault 2.8 % (55 casos), wilt 5.4 %, analcatdata_authorship 6.5 %, pc1 6.9 %, first-order-theorem-proving 7.9 %, climate-model-simulation-crashes 8.5 %. La menor cantidad absoluta (46, en climate) alcanza para 10 folds estratificados.
- Implication: la accuracy queda cerca de la de la clase mayoritaria y se mueve poco. → El diseño tiene que reportar además una métrica de probabilidades (Brier o log-loss).

### F04 — Algunas columnas que OpenML marca como ignoradas no se descargan
- Kind: blind
- Evidence: segment tiene 18 atributos (los metadatos dicen 19) y climate-model-simulation-crashes 18 (dicen 20). `fetch_openml` saca las columnas marcadas como ignoradas o identificadores.
- Implication: ninguna; un identificador entre los atributos sería una fuga. → Se usan los atributos que entrega `fetch_openml`.

### F05 — Hay atributos constantes en dos datasets
- Kind: blind
- Evidence: optdigits tiene 2 y segment 1.
- Implication: no aportan candidatos ni cambian los cortes, pero sí cuentan para `max_features`, igual en todos los métodos. → Ninguna.

### F06 — Las cuatro versiones de mfeat son los mismos dígitos
- Kind: blind
- Evidence: mfeat-fourier, mfeat-zernike, mfeat-karhunen y mfeat-morphological tienen 2000 filas, 10 clases de 200 y su descripción en OpenML dice que los patrones de los distintos datasets corresponden al mismo carácter original. El sorteo dejó fourier y zernike en desarrollo, y karhunen y morphological apartados.
- Implication: no son cuatro observaciones independientes para los tests entre datasets (H1.1, H1.2, "la mayoría de los datasets"), y lo que se aprenda en desarrollo con dos de ellas puede pasar a las otras dos. → El diseño decide si cuentan como un solo dataset en el análisis; la partición no se cambia, porque moverlos ahora sería elegir a mano.

### F07 — pendigits y optdigits tienen escritores repetidos sin identificador
- Kind: blind
- Evidence: según sus descripciones, pendigits tiene 44 escritores y optdigits 43 personas; ninguno trae una columna de escritor.
- Implication: la validación cruzada por filas mide generalización a casos nuevos de los mismos escritores, igual para todos los métodos. → Las afirmaciones son sobre filas i.i.d., no sobre escritores nuevos.

### F08 — numerai28.6 está cifrado y casi balanceado
- Kind: blind
- Evidence: 96 320 filas, 21 atributos sin nombre, clases 49.5 % / 50.5 %.
- Implication: no se sabe qué miden los atributos. Si el error queda cerca del azar, la varianza va a dominar. → Ninguna; se mantiene por el criterio fijo.

## Terms operationalized from the data
- "la mayoría de los datasets" (H1.1, H1.2): los 19 apartados, con la salvedad de F06.
- "error de cada árbol" e "igual accuracy": en los datasets desbalanceados (F03) conviene una métrica de probabilidades además de la accuracy; lo fija el diseño.

## Reproduction
- Reports: `docs/project/data-reports/` (`openml-cc18-metadata.json`, `profile.md`).
- EDA code: `experiments/datasets.py`, `experiments/profile_datasets.py`.
- Commands:
  ```bash
  uv run python experiments/datasets.py snapshot   # solo para refrescar los metadatos (red)
  uv run python experiments/datasets.py select     # criterios y sorteo -> experiments/datasets.csv
  uv run python experiments/datasets.py fetch      # descarga y controla los hashes
  cd experiments && uv run python profile_datasets.py > ../docs/project/data-reports/profile.md
  ```

## Deviations
