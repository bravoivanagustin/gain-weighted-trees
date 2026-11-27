# 0006 — Criterio de la capa 3: diferencia pareada de accuracy dentro de 3 errores estándar

- **Estado:** Aceptada. Precisa el punto 3 de [0001](0001-verificacion-en-capas.md), que no cambia en lo demás.
- **Spec:** `.claude/specs/01-cart-tree.md` §7.2, capa 3

## Contexto

0001 pedía que, con `max_features < d`, "la accuracy media sobre 30 semillas esté dentro de ±2 desvíos de la de sklearn", sin decir qué desvío:

- **Desvío entre semillas** (de cada accuracy individual): la tolerancia es enorme y no detecta casi nada.
- **Error estándar de la media, con 2 errores:** falla por azar alrededor del 5 % de las veces en cada dataset, aunque el árbol esté bien. Con 3 datasets, ~14 %.

Tampoco decía con qué datos, con qué partición ni si las dos implementaciones comparten la partición.

## Decisión

- Datos `load_iris`, `load_breast_cancer` y `load_wine`, con `max_features="sqrt"`.
- 30 semillas `s = 0..29`. Cada semilla fija la partición (`train_test_split(test_size=0.3, stratify=y, random_state=s)`) y el `random_state` de los dos árboles, que se entrenan sobre la **misma** partición.
- Comparación **pareada**: `d_s = acc_nuestra − acc_sklearn`. Pasa si `|mean(d)| <= 3 · std(d, ddof=1) / sqrt(30)` en cada dataset.
- Con las semillas fijas, el test es determinista. Si falla, se investiga; no se cambian las semillas para que pase.

## Por qué

- Parear por partición saca de la comparación la variación debida a la partición, que es la mayor parte, así que el test tiene más potencia con las mismas 30 semillas.
- 3 errores estándar dejan una probabilidad de falsa alarma de ~0.3 % por dataset (~1 % con los tres), y siguen detectando diferencias sistemáticas del orden de un error estándar grande.

## Alternativas descartadas

- **±2 desvíos entre semillas:** demasiado laxo.
- **±2 errores estándar sin parear:** falsas alarmas frecuentes y menos potencia.
- **Test de hipótesis formal (Wilcoxon, t pareado con un α fijo):** equivalente en la práctica a este umbral, pero menos legible en un test unitario.

## Consecuencias

- Si un dataset da `std(d) = 0` (las dos implementaciones aciertan lo mismo en todas las semillas), la condición exige `mean(d) = 0`, que en ese caso se cumple.
- Este criterio también sirve de modelo para el control "α → ∞ reproduce RF" de la fase 4, aunque ese control se define en su propia spec.
