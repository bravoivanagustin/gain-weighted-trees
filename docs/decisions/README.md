# Registro de decisiones

Cada archivo registra una decisión de diseño que tenía alternativas razonables: el contexto, qué se decidió y qué se descartó y por qué. La spec (`.claude/specs/`) dice **qué** hace el código; este registro guarda **por qué no se hizo otra cosa**.

Formato: `NNNN-titulo-corto.md`, numeración correlativa. Una decisión no se borra: si cambia, se escribe una nueva que la reemplaza y se marca la vieja como "Reemplazada por NNNN".

| N.º | Decisión | Estado |
|---|---|---|
| [0001](0001-verificacion-en-capas.md) | Verificar contra sklearn en capas y no copiar su desempate entre atributos | Aceptada |
| [0002](0002-pesos-enteros-y-bootstrap.md) | `sample_weight` entero desde la fase 1; bootstrap como pesos | Aceptada |
| [0003](0003-aritmetica-igual-a-sklearn.md) | Reproducir la aritmética de sklearn (float32, clave del argmin, fórmula de la mejora) | Aceptada |
| [0004](0004-nan-rechazado.md) | `NaN` en `X` da `ValueError` | Aceptada |
| [0005](0005-versiones-fijadas.md) | Python 3.13 para desarrollo y sklearn fijado en `>=1.8,<1.9` | Aceptada |
| [0006](0006-criterio-capa-3.md) | Criterio de la capa 3: diferencia pareada de accuracy dentro de 3 errores estándar | Aceptada |
| [0007](0007-sin-optimizar-en-fase-1.md) | No optimizar el árbol en la fase 1: los objetivos de rendimiento se cumplen | Aceptada |
| [0008](0008-softmax-normalizado-por-el-maximo.md) | Familia principal: softmax sobre la ganancia normalizada por el máximo del nodo; secundaria con `n_t · gain` | Aceptada |
| [0009](0009-sorteo-plano-sin-corregir-umbrales.md) | Sorteo plano sobre todos los cortes, sin corregir por la cantidad de umbrales; diagnóstico registrado | Aceptada |
| [0010](0010-cortes-con-ganancia-cero.md) | Con todas las ganancias en 0 se elige como la fase 1; si hay positivas, las nulas no se sortean; T → ∞ no es ExtraTrees | Aceptada |
| [0011](0011-temperatura-cero-y-tolerancia.md) | T = 0 es `BestSplitSelector` (control exacto contra la fase 1); ganancias ≤ 1e-12 cuentan como 0 | Aceptada |
| [0012](0012-filtrar-cortes-por-min-impurity-decrease.md) | Con `min_impurity_decrease > 0`, el selector solo ve los cortes que lo cumplen | Aceptada |
| [0013](0013-fidelidad-de-dietterich-y-multinomial-rf.md) | Dietterich solo sortea entre cortes con ganancia positiva; Multinomial RF sigue al código oficial salvo con todas las ganancias nulas | Aceptada |
| [0014](0014-costo-del-selector-medido-sobre-el-mismo-arbol.md) | El costo del selector se mide sobre el mismo árbol (`fit / (fit − select) < 1.5`), no comparando árboles distintos | Aceptada |
| [0015](0015-datasets-y-apartados.md) | Datasets: OpenML-CC18 numéricos (29), un tercio para desarrollo y dos tercios apartados; la unidad de partición es el dataset | Aceptada; el punto 3 lo reemplaza 0016 |
| [0016](0016-protocolo-de-medicion-y-rho.md) | Un solo protocolo de medición (pool 2m, K = 20 conjuntos de entrenamiento) y ρ = fracción de la varianza de un árbol debida al conjunto de entrenamiento | Aceptada |
| [0017](0017-semillas-del-bosque.md) | Un generador hijo por árbol (`spawn`), con el bootstrap primero: mismo bootstrap en todos los métodos con la misma semilla | Aceptada |
| [0018](0018-margen-de-los-controles-del-bosque.md) | Controles del bosque contra sklearn: margen con Bonferroni sobre todas las comparaciones (1 % para el conjunto) y control árbol por árbol con los mismos pesos | Aceptada |
| [0019](0019-sin-minimos-efectos-a-priori.md) | Reglas de H1.1 y H1.2 sin mínimos efectos: solo la dirección pre-registrada, el tamaño con IC; δ = 0.5 pp queda como definición de "igual accuracy" | Aceptada |
| [0020](0020-grilla-de-la-familia-y-delta.md) | Grilla de T de la familia desde los pilotos E002–E004 (12 configuraciones, dos escalas); δ = 0.5 pp fijo también en el veredicto de H1.1 | Aceptada |
| [0021](0021-maximos-locales.md) | Variante de máximos locales (Q3): parámetro `local_maxima` de `GainWeightedSelector`, mesetas contadas una vez, comparación de H3.1 solo contra top-p | Aceptada |
| [0022](0022-h31-confirmatoria-y-control-top-p.md) | H3.1 confirmatoria: Δρ de máximos locales contra el sorteo plano, control de top-p calibrado con la cantidad de candidatos (E007), familia propia con α = 0.05 | Aceptada |
| [0023](0023-seleccion-por-dataset-con-validacion.md) | H1.1 elige la configuración de RF y de la familia en cada dataset por accuracy en validación (el resto del pool, V_k); reemplaza la elección única en desarrollo | Aceptada |
