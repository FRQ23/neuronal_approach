# Presentación — Redes Neuronales Densas Multicapa

**Curso:** Soft Computing / Redes Neuronales  
**Entregables:** regresión + clasificación con redes densas (máx. 10 capas) en PyTorch.

---

## 1. Datasets seleccionados

### Regresión — Polymarket BTC 5-Minute High-Frequency Tick Data
https://www.kaggle.com/datasets/namz8888/polymarket-btc-5-minute-high-frequency-tick-data

Dataset de tick data de 5 minutos que combina, por cada evento:
- precios spot de BTC en **Binance / Coinbase / Kraken**,
- mid-prices, bids, asks y spreads del mercado binario **Polymarket** *"¿BTC terminará arriba o abajo dentro de 5 min?"*,
- `offset_s` = segundos transcurridos desde el inicio de la ventana (0–300 s).

13.3 M de ticks en el archivo original; usamos **50 000 filas submuestreadas** al azar.

**Target:** `up_mid` ∈ [0, 1] — mid-price del side "UP" de Polymarket. Es decir, la probabilidad que el mercado le asigna a que BTC termine arriba.

### Clasificación — Handwriting Recognition Dataset
https://www.kaggle.com/datasets/algozee/handwriting-recognition-dataset

CSV con **12 000 muestras** de escritura a mano (metadata, no imágenes). Cada muestra describe un texto escrito por un writer con atributos estilográficos.

**Target:** `language` ∈ { English, Urdu } (binaria, balance 60/40).

### ¿Por qué los elegí?

- **BTC / Polymarket**: dataset financiero real, tabular puro, con un target continuo acotado en [0, 1] — el reto es aprender a reconstruir la probabilidad implícita del mercado a partir de señales cross-exchange, un problema de pricing clásico en arbitraje estadístico.
- **Handwriting**: tiene features numéricas (`slant_angle`, `character_size`, `spacing_between_words`, `skew_angle`, etc.) y categóricas (`sample_level`, `stroke_thickness`, `blur_level`, `noise_level`). Es un ejemplo limpio de clasificación tabular binaria donde una red densa puede aprender patrones de estilo no lineales entre los dos idiomas.

> Nota: se **excluye** `script_type` del set de features porque mapea 1:1 con `language` (Latin↔English, Arabic↔Urdu) y filtraría el target.

---

## 2. Regresión — arquitectura y resultados

### 2.1 Preprocesamiento

1. Leer parquet, quedarse con las columnas `binance_price, coinbase_price, kraken_price, offset_s, up_spread, down_spread, down_mid` (features) y `up_mid` (target).
2. `dropna()` y submuestreo aleatorio a 50 000 filas (seed = 42).
3. Split 80/20 (train/test, seed = 42).
4. **Estandarización** de features con `StandardScaler` (z-score) ajustado solo en train.
5. El target `up_mid` ya está en [0, 1] → **no se escala** (se fuerza con `Sigmoid` de salida).
6. `DataLoader` con batch = 512 (train) y 1024 (test).

### 2.2 Arquitectura (summary de torchinfo)

**5 capas lineales densas → 27 905 parámetros.**

```
==========================================================================================
Layer (type:depth-idx)                   Output Shape              Param #
==========================================================================================
RegNet                                   [1, 1]                    --
├─Sequential: 1-1                        [1, 1]                    --
│    └─Linear: 2-1                       [1, 128]                  1,024
│    └─ReLU: 2-2                         [1, 128]                  --
│    └─Linear: 2-3                       [1, 128]                  16,512
│    └─GELU: 2-4                         [1, 128]                  --
│    └─Linear: 2-5                       [1, 64]                   8,256
│    └─ReLU: 2-6                         [1, 64]                   --
│    └─Linear: 2-7                       [1, 32]                   2,080
│    └─Tanh: 2-8                         [1, 32]                   --
│    └─Linear: 2-9                       [1, 1]                    33
│    └─Sigmoid: 2-10                     [1, 1]                    --
==========================================================================================
Total params: 27,905
Trainable params: 27,905
Non-trainable params: 0
==========================================================================================
```

| # | Capa          | Neuronas | Activación |
|---|---------------|---------:|------------|
| 1 | Linear        |      128 | ReLU       |
| 2 | Linear        |      128 | GELU       |
| 3 | Linear        |       64 | ReLU       |
| 4 | Linear        |       32 | Tanh       |
| 5 | Linear (out)  |        1 | Sigmoid    |

**Función de pérdida:** `nn.MSELoss` (error cuadrático medio).  
**Optimizador:** `torch.optim.Adam` — `lr = 1e-3`, `betas = (0.9, 0.999)`, `weight_decay = 1e-5`.  
**Épocas:** 30, batch 512.

### 2.3 Métricas finales (test) — **Variante A** (con `down_mid`)

| Métrica            | Valor    |
|--------------------|---------:|
| MSE (loss)         | 0.00004  |
| **R²**             | **0.9994** |

### 2.4 Gráficas — Variante A

![Curva de pérdida — Regresión BTC](loss_reg.png)

![Scatter y líneas sobrelapadas](reg_scatter_lines.png)

**Izquierda:** scatter `y` vs `ŷ` — los puntos caen casi exactamente sobre la recta ideal `y = ŷ`.  
**Derecha:** 200 muestras del test ordenadas por `y`, con `y` real (azul) y `ŷ` (naranja) casi perfectamente sobrelapadas.

### 2.5 Variante B — sin `down_mid` (más realista)

`up_mid` y `down_mid` son **complementarios** en Polymarket (`up_mid + down_mid ≈ 1`), así que la variante A casi aprende `up_mid ≈ 1 − down_mid`. Reentrenamos excluyendo `down_mid` para evaluar qué tanta señal hay **solo** en los precios spot cross-exchange y spreads.

**Features (6):** `binance_price, coinbase_price, kraken_price, offset_s, up_spread, down_spread`.  
Misma arquitectura, mismo optimizador (Adam `lr=1e-3`), 40 épocas.

| Métrica | Variante A (con `down_mid`) | **Variante B** (sin `down_mid`) |
|---|---:|---:|
| MSE test | 0.00004 | 0.07796 |
| **R²** test | **0.9994** | **0.0003** |

![Scatter y líneas — variante B](reg_scatter_lines_v2.png)

**Interpretación:** sin `down_mid` la red colapsa a predecir la media (~0.5) para toda muestra y R² ≈ 0. Esto evidencia que los precios spot de BTC por sí solos **no** contienen suficiente información para reconstruir la probabilidad implícita de Polymarket en la escala de 5 minutos; la señal dominante es el propio order book complementario del mercado. Un hallazgo honesto que vale la pena reportar.

---

## 3. Clasificación — arquitectura y resultados

### 3.1 Preprocesamiento

1. Leer CSV, separar features numéricas (10) y categóricas (4: `sample_level, stroke_thickness, blur_level, noise_level`).
2. Las **categóricas se codifican** con `LabelEncoder` (ordinal).
3. Se **excluye** `script_type` porque es equivalente al target.
4. Target `language` con `LabelEncoder` → `{English: 0, Urdu: 1}`.
5. Split 80/20 **estratificado** por `language` (seed = 42).
6. Estandarización con `StandardScaler` ajustada solo en train.
7. `DataLoader` con batch = 128 (train) y 256 (test).

### 3.2 Arquitectura (summary de torchinfo)

**6 capas lineales densas + 1 Dropout → 8 818 parámetros.** Entrada 14 features, salida 2 logits.

```
==========================================================================================
Layer (type:depth-idx)                   Output Shape              Param #
==========================================================================================
ClsNet                                   [1, 2]                    --
├─Sequential: 1-1                        [1, 2]                    --
│    └─Linear: 2-1                       [1, 64]                   960
│    └─ReLU: 2-2                         [1, 64]                   --
│    └─Linear: 2-3                       [1, 64]                   4,160
│    └─LeakyReLU: 2-4                    [1, 64]                   --
│    └─Linear: 2-5                       [1, 32]                   2,080
│    └─ReLU: 2-6                         [1, 32]                   --
│    └─Linear: 2-7                       [1, 32]                   1,056
│    └─GELU: 2-8                         [1, 32]                   --
│    └─Dropout: 2-9                      [1, 32]                   --
│    └─Linear: 2-10                      [1, 16]                   528
│    └─Tanh: 2-11                        [1, 16]                   --
│    └─Linear: 2-12                      [1, 2]                    34
==========================================================================================
Total params: 8,818
Trainable params: 8,818
Non-trainable params: 0
==========================================================================================
```

| # | Capa          | Neuronas | Activación |
|---|---------------|---------:|------------|
| 1 | Linear        |       64 | ReLU       |
| 2 | Linear        |       64 | LeakyReLU (0.1) |
| 3 | Linear        |       32 | ReLU       |
| 4 | Linear        |       32 | GELU       |
|   | Dropout(0.2)  |        — | —          |
| 5 | Linear        |       16 | Tanh       |
| 6 | Linear (out)  |        2 | — (logits) |

**Función de pérdida:** `nn.CrossEntropyLoss` (aplica softmax internamente).  
**Optimizador:** `torch.optim.AdamW` — `lr = 1e-3`, `betas = (0.9, 0.999)`, `weight_decay = 1e-4`.  
**Épocas:** 40, batch 128.

### 3.3 Métricas finales (test)

| Métrica               | Valor     |
|-----------------------|----------:|
| CrossEntropy (loss)   | 0.1466    |
| **Precisión total**   | **0.9529 (2287 / 2400)** |
| F1 macro              | 0.95      |

Reporte:
```
               precision    recall  f1-score   support
     English       0.96      0.96      0.96      1437
        Urdu       0.94      0.95      0.94       963
    accuracy                           0.95      2400
```

### 3.4 Gráficas

![Pérdida y Accuracy](loss_cls.png)

![Matriz de confusión](confusion_matrix.png)

**Muestra aleatoria de 10 predicciones de test** (seed = 42):

| idx  | y_real  | y_pred  | acierto |
|------|---------|---------|---------|
| 206  | Urdu    | Urdu    | ✓       |
| 1851 | English | English | ✓       |
| 213  | English | English | ✓       |
| 1566 | Urdu    | Urdu    | ✓       |
| 1050 | English | English | ✓       |
| 1037 | Urdu    | Urdu    | ✓       |
| 1672 | Urdu    | Urdu    | ✓       |
| 226  | English | English | ✓       |
| 483  | English | English | ✓       |
| 2057 | English | English | ✓       |

10 / 10 correctas en la muestra.

---

## 4. Resumen ejecutivo

| Problema     | Dataset                       | Arquitectura         | Loss         | Optimizer       | Métrica clave      |
|--------------|-------------------------------|----------------------|--------------|-----------------|--------------------|
| Regresión A  | Polymarket BTC (con `down_mid`) | Dense 5 capas (7→128→128→64→32→1) | MSE          | Adam (lr=1e-3)  | **R² = 0.9994**    |
| Regresión B  | Polymarket BTC (sin `down_mid`) | Dense 5 capas (6→128→128→64→32→1) | MSE          | Adam (lr=1e-3)  | **R² = 0.0003**    |
| Clasificación| Handwriting (English/Urdu)    | Dense 6 capas (14→64→64→32→32→16→2) | CrossEntropy | AdamW (lr=1e-3) | **Acc = 95.3 %**   |

El código completo está en [notebook.ipynb](notebook.ipynb).
