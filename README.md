# Mapeo de code blocks consciente del receptor CNN

Simulación de enlace PDSCH (downlink NR, una capa) para estudiar cómo repartir
un presupuesto de latencia D entre el futuro que ve una CNN de estimación de
canal y la profundidad de interleaving de los code blocks (CB). Escenario: tren
de alta velocidad a ~7 GHz, SCS 30 kHz.

Este repositorio cubre los pasos 1 a 5 de la especificación (sin CNN).

## Estructura

| Ruta | Contenido |
|---|---|
| `cbi/config.py` | Configuración única (`SimConfig`, dataclass) y carga desde YAML |
| `cbi/nr.py` | Rejilla PDSCH: TBS/segmentación, DMRS tipo 1, CP NR, RE de datos |
| `cbi/codec.py` | Codificación DL-SCH y decodificación por CB |
| `cbi/ldpc_fast.py` | BP LDPC (flooding, sum-product) en numba con parada anticipada |
| `cbi/mapping.py` | Mapeo símbolos → RE (módulo independiente) |
| `cbi/channel.py` | Canal TDL/CDL en el tiempo por trayectos (ICI incluida) |
| `cbi/estimation.py` | LS en DMRS + interpolación lineal (paso 5) |
| `cbi/chain.py` | Cadena completa (`Link`) |
| `cbi/latency.py` | Modelo de latencia (paso 2) |
| `cbi/latency_measure.py` | Latencia medida en la cadena |
| `cbi/sim.py` | Monte Carlo de BLER con comparación pareada de mapeos |
| `config/base.yaml` | Configuración base |
| `experiments/` | Un script por experimento; los resultados van a `results/` (CSV) y las figuras a `figures/`, generadas desde los CSV |
| `tests/` | Tests de cada paso (`pytest -q tests/`) |

## Instalación

```bash
pip install -r requirements.txt
```

Sionna 2.2.1 (PyTorch). Todo con semillas fijas (`seed`, `mapping_seed`).

## Cadena (paso 1)

bits → CRC TB → segmentación + CRC CB → LDPC 5G + rate matching (rv0) →
intercalado de bits → scrambling PDSCH → QAM → **mapeo** → DMRS → OFDM con CP NR
→ canal TDL/CDL en el tiempo → demodulación OFDM → ruido → CSI → MRC → LLR →
deshacer mapeo → decodificación LDPC por CB.

### Mapeos (`cbi/mapping.py`)

Permutación de los símbolos modulados sobre los RE de datos:

- `freq_first`: orden NR (TS 38.211 §7.3.1.5: subportadora, luego símbolo).
- `time_first`: dentro de cada ventana, símbolo y luego subportadora.
- `time_first_fi`: time-first recorriendo las subportadoras con un intercalador
  fila-columna (columnas = nº de CB de la ventana) para que cada CB conserve
  diversidad en frecuencia. Se añadió porque time-first puro deja a cada CB en
  una franja estrecha de subportadoras.
- `random`: permutación aleatoria con semilla fija dentro de cada ventana.

Ventanas de profundidad P (`interleaver_depth`) en modo `cb_groups`, que es el
modo por defecto: grupos de CB enteros consecutivos cuya extensión
frequency-first cabe en P símbolos. Así cada CB queda dentro de una ventana y la
latencia es P_eff + g con P_eff ≤ P, como supone el modelo. El modo `symbols`
(ventanas fijas de P símbolos) puede partir un CB entre dos ventanas; un test lo
muestra. Las ventanas pueden abarcar varios slots.

## Decisiones y desviaciones (supuestos, no medidas)

1. **`L_C` es la duración de un code block**, no del codeword NR (confirmado).
2. **PDSCH en los 14 símbolos**, 2 grupos CDM sin datos: los símbolos DMRS no
   llevan datos y la DMRS va con +3 dB (TS 38.214 Tabla 4.1-1). Secuencia DMRS
   de TS 38.211 §7.4.1.1.1 con n_SCID = 0 y BWP desde el CRB 0 (confirmado).
3. **Repetición en el rate matching.** Con QPSK R = 0,30 (MCS 4), TS 38.212
   exige BG1 y E_r supera el circular buffer en ~9 %. Ni `LDPC5GEncoder` ni
   `TBEncoder` de Sionna lo admiten. `cbi/codec.py` reutiliza de Sionna el CRC, el
   LDPC, el intercalador de bits y el scrambler, y lee el buffer de forma
   cíclica; en recepción se suman los LLR repetidos. En los casos sin repetición
   la salida es idéntica bit a bit a la de `TBEncoder` (test). Con `pos3` y QPSK
   el TBS baja de 3824 y se usa BG2 (TS 38.212 §7.2.2).
4. **Decodificación por CB.** `TBDecoder` de Sionna solo da el CRC del TB. Se
   decodifica cada CB y se compara con lo transmitido (genio): error exacto de
   cada CB.
5. **Decodificador LDPC.** BP sum-product, flooding, máximo 20 iteraciones y
   LLR recortados a 20, como `LDPC5GDecoder` por defecto. Se implementa en numba
   con parada anticipada cuando se cumple el síndrome, porque el de Sionna tarda
   ~0,1–0,2 s por CB en CPU. En el test de equivalencia (600 CB en la zona de
   caída) las decisiones son idénticas a las de Sionna. `ldpc_decoder: sionna`
   usa el de Sionna (recomendable en GPU).
6. **Canal por trayectos.** y(t) = Σ_p a_p(t)·x(t − τ_p), con a_p(t) y τ_p de
   TDL/CDL de Sionna. Los coeficientes se generan a fs/16 y se interpolan
   linealmente; el retardo fraccionario se aplica en frecuencia (exacto para
   banda limitada). Es el límite de `cir_to_time_channel` + `ApplyTimeChannel`
   al ampliar la ventana de la sinc (test: −59 dB de diferencia con ventana
   ±200 muestras; −73 dB frente a la convolución exacta), pero con mucha menos
   memoria, lo que hace viable 100 MHz en CPU. CDL con antenas omni de un
   elemento (potencia media 1, comprobado). Delay spread 100 ns (nominal en TR
   38.901).
7. **CSI perfecta con ICI.** Se usa el canal medio de cada símbolo, es decir, la
   media de a_p(t) sobre la ventana FFT, que es exactamente el término diagonal
   de la matriz de ICI. La ICI se mide (Y − H̄X sin ruido) y su potencia media
   por símbolo y antena se suma al ruido en los LLR. Las estadísticas de ruido e
   ICI se suponen conocidas también con LS.
8. **Ruido en frecuencia.** Se añade tras el demodulador. La FFT de Sionna es
   unitaria, así que es estadísticamente idéntico a añadirlo en el tiempo, y
   permite reutilizar el canal para todas las SNR. SNR = Es/N0 por RE de datos.
9. **Comparación pareada.** Todos los mapeos de un caso ven las mismas
   realizaciones de canal y el mismo ruido.
10. **g_piloto.** Si el futuro de la CNN no llega al siguiente DMRS, el receptor
    espera al piloto: g = max(min(h, L_img − pos), g_piloto). Con g_piloto = 0 se
    recupera el modelo de la especificación. La interpolación LS en tiempo usa el
    DMRS del slot siguiente; los experimentos con LS añaden un slot de guarda que
    no cuenta en el BLER.

## Tests

```bash
python -m pytest -q tests/
```

Paso 1: identidad del mapeo (los cuatro mapeos y los dos modos de ventana),
orden de TS 38.211 frente al `ResourceGridMapper` de Sionna, TBS y número de CB,
CP, DMRS, códec bit a bit frente a `TBEncoder`, decodificador frente al de
Sionna, canal frente a Sionna y a la convolución exacta, ausencia de ICI con
canal estático, BLER en AWGN frente a la referencia de Sionna (TBEncoder +
TBDecoder sin rejilla), y BLER igual para todos los mapeos con canal estático
plano y con AWGN.

Paso 2: modo por bloques (los seis casos), Tabla IV y latencia medida en la
cadena frente al modelo.

Paso 5: LS exacto sin ruido en canal plano, error de interpolación pequeño en
canal estático y error menor cuantos más DMRS a 500 km/h.

## Resultados del paso 5 (LS, 20 MHz 16QAM, CDL-C, 500 km/h)

Medido (`results/step5_ls.csv`): el BLER de CB a 20 dB es ~98 % (front-loaded),
~90 % (pos1) y ~30 % (pos3) con todos los mapeos; ninguna curva llega al 10 %.
Con CSI perfecta, la misma configuración da BLER = 10 % en ~10,2–11,4 dB.

Comprobación (sin ruido, NMSE del LS interpolado frente al canal medio por
símbolo): -56 dB a 0 km/h, -40 dB a 30 km/h, -23/-27 dB a 120 km/h y
-5/-9 dB a 500 km/h (pos1/pos3). El fallo a 500 km/h se debe a la
interpolación lineal en tiempo: con fD = 3,2 kHz la fase del canal gira
~2,2 rad entre DMRS separados 3 símbolos. No es un error de la cadena.
A 120 km/h el LS funciona (BLER 3 % a 15 dB frente a 0 % con CSI perfecta).

## Referencia LMMSE (`cbi/lmmse.py`)

LMMSE separable (frecuencia y luego tiempo), como el `LMMSEChannelEstimator`
de Sionna, pero con el filtro temporal limitado a 2 DMRS anteriores y
`lmmse_future_dmrs` siguientes (por defecto 1: misma latencia que el LS). El
de Sionna usa todos los pilotos de la rejilla, también los futuros. Dos
variantes de estadísticas: `lmmse` (estimadas del propio canal: cota de un
estimador lineal clásico) y `lmmse_robust` (PDP uniforme en el CP + Jakes con
fD conocido).

Medido a 500 km/h, 20 MHz 16QAM, `pos3` (BLER de CB a 20 dB):

| P | Estimador | freq-first | aleatorio | time-first + interl. frec. |
|---|---|---|---|---|
| 14 | LS | 32 % | 34 % | 33 % |
| 14 | LMMSE | 17 % | 15 % | 14 % |
| 28 | LS | 32 % | 29 % | 31 % |
| 28 | LMMSE | 16 % | 10 % | 9 % |

NMSE del LMMSE (500 km/h, `pos3`, 20 dB) según los DMRS futuros que usa:
1 → −14,4 dB, 2 → −17,3 dB, 3 → −18,4 dB, 4 → −20,2 dB. Cada DMRS futuro
adicional cuesta ~3 símbolos de latencia: es el análogo clásico del futuro g
de la CNN.

## Cómo lanzar el barrido completo (servidor)

```bash
git clone https://github.com/eiradier/CNN_interleaving.git
cd CNN_interleaving
python3 -m venv .venv && source .venv/bin/activate     # Python >= 3.11
pip install -r requirements.txt
python -m pytest -q tests/test_step2.py tests/test_lmmse.py   # comprobación rápida (~1 min)
nohup bash experiments/run_sweep.sh 16 4 > logs_sweep.out 2>&1 &
```

`run_sweep.sh TRABAJOS HILOS`: número de trabajos en paralelo y hilos de cada
uno (TRABAJOS × HILOS ≈ núcleos disponibles). Genera 42 trabajos (15 del paso
3 a 120/350/1000 km/h y 27 del paso 5 a 120/350/500 km/h con LS, LMMSE y LMMSE
robusto), cada uno con su CSV en `results/parts/` y su log en `logs/`. Si se
corta, se relanza el mismo comando y salta lo ya simulado.

Seguimiento: `tail -n 3 logs/*.log` (cada caso escribe "N lotes, T s" al
terminar).

Al acabar:

```bash
python experiments/merge_results.py     # une results/parts/ en los CSV canónicos
python experiments/report_step3.py      # tabla + figuras del paso 3
python experiments/report_step5.py      # tabla del paso 5
git add results figures && git commit -m "Barrido completo" && git push
```

Va en CPU (decodificador LDPC en numba). No se ha probado en GPU.

## Pasos 6-7 (primera iteración): dataset y SRCNN a 20 MHz

Supuestos (no hay código de referencia de la Tabla IV):

- Entrada de la CNN: LS en DMRS interpolado solo en frecuencia; los símbolos sin
  DMRS llevan el último DMRS anterior (no usa futuro). La CNN estima el canal de
  todos los símbolos de su ventana: no hay interpolación temporal posterior.
- Etiqueta: canal medio de cada símbolo (el de la CSI perfecta).
- Representación en "retardo" con DCT-II (64 coeficientes) en vez de IFFT: la
  IFFT truncada deja un suelo de ~-23 dB por la fuga en los bordes de la banda;
  la DCT, ~-48 dB.
- SRCNN 9x9-5x5-5x5, 64/32 filtros, padding "same", L_img = 14. Un modelo por
  ancho de banda y patrón DMRS.
- Dataset (`experiments/step6_dataset.py`, en `~/cbi_data`, fuera del repo):
  20 000 tramas de 4 slots, CDL-A/C/D, velocidad uniforme 50-1000 km/h, SNR
  uniforme -5..30 dB.

Resultado (NMSE en la cadena, `experiments/step7_eval_nmse.py`): la SRCNN se
queda claramente por debajo del LMMSE ideal, con un suelo a SNR alta (pos3,
120 km/h: -28 dB frente a -38 dB). A 500 km/h, con latencia parecida
(g ~ 2-4 frente a esperar 1 DMRS), iguala al LMMSE con 1 DMRS futuro, pero no
al de 2-3. Aprendizaje residual + pérdida NMSE apenas mejora (~1 dB).

### Segunda iteración: ResNet dilatada + canales extra + LMMSE robusto

- ResNet dilatada (8 bloques residuales, dilataciones 1-2-4-8, ~595 000
  parámetros), salida residual, pérdida NMSE por ejemplo.
- Entrada ampliada: indicador de DMRS, antigüedad del DMRS retenido y SNR
  (supuesta conocida, como en el LMMSE ideal).
- Evaluación con LMMSE robusto (PDP uniforme en el CP + Jakes con fD conocido).

NMSE a 20 dB, pos3 (CNN con g símbolos futuros; el LMMSE con f DMRS futuros
espera hasta ~3f símbolos): a 350 km/h, CNN g=2 -25,6 dB frente a LMMSE ideal
f=1 -24,1 y robusto f=1 -22,0; a 500 km/h, CNN g=2 -19,5 frente a -15,6 y
-13,4, y CNN g=6 -22,4 frente a ideal f=3 -22,8 y robusto f=3 -19,4. A
120 km/h la CNN queda cerca del LMMSE con 1 DMRS futuro (-32 frente a -33 dB)
y por debajo a SNR muy alta. Con pos1 a 350-500 km/h la CNN gana 1-2 dB al
LMMSE, pero el error sigue siendo alto (-6 a -10 dB).
