# Resumen para el artículo: mapeo de code blocks consciente del receptor

Documento de trabajo para redactar el artículo. Recoge el diseño, las decisiones,
las validaciones y los resultados de los pasos 1 a 5 (cadena, modelo de latencia,
techo con CSI perfecta y estimadores clásicos), más un resumen de los pasos 6-7
(CNN) tal como están en el repositorio.

Fuente de los números: repositorio `eiradier/CNN_interleaving`, commit `139e75f`
(21-12-2026), ficheros de `results/`. Convención:

- **[M]** medido en simulación (con el fichero de origen);
- **[S]** supuesto o decisión de diseño (hay que justificarlo en el texto);
- **[P]** pendiente.

---

## 1. Pregunta de investigación

En un enlace con requisito de latencia, el receptor dispone de un presupuesto D
(en símbolos OFDM) desde que un code block (CB) está listo para transmitirse
hasta que se puede decodificar. Ese presupuesto se puede gastar en dos cosas:

1. **Mirar hacia delante en el estimador de canal**: una CNN (o un LMMSE) que
   espera g símbolos futuros estima mejor el canal del símbolo actual.
2. **Intercalar los CB en el tiempo** con profundidad P: cada CB ve más
   realizaciones del canal (diversidad temporal) y es más robusto a símbolos mal
   estimados.

Pregunta: **¿cómo repartir D entre g y P?** Escenario: PDSCH downlink, alineado
con 6G, en tren de alta velocidad a ~7 GHz (120-1000 km/h).

## 2. Contribuciones propuestas

1. **Modelo de latencia** que une interleaving y estimador: D = P + g, con
   g = max(min(h, L_img − pos), g_piloto), modo deslizante y modo por bloques, y
   la regla "el interleaving no empeora la referencia si P + g ≤ L_C + h". Está
   validado frente a la latencia medida CB a CB en la cadena.
2. **Cuantificación del techo de diversidad** con CSI perfecta e ICI: entre 0,4 y
   1,8 dB a 350-1000 km/h, con P = 28 y mapeo aleatorio o time-first con
   intercalado en frecuencia [M].
3. **El mismo compromiso existe para el estimador clásico**: un LMMSE con f DMRS
   futuros es el análogo clásico del futuro g de la CNN. Se recomienda presentar
   el problema de forma general (latencia del estimador frente a profundidad de
   interleaving) y la CNN como una instancia aprendida.
4. **El interleaving gana más cuando la estimación es imperfecta** (a 350 km/h:
   ~2 dB con LMMSE frente a ~1 dB con CSI perfecta) [M].
5. **Comparación a igual latencia** de CSI perfecta, LS, LMMSE ideal, LMMSE
   robusto y tres CNN (SRCNN, ResNet dilatada, U-Net) [M, pasos 6-7].
6. Cadena reproducible y validada (código abierto, semillas, 200+ tests).

## 3. Modelo del sistema [S]

| Elemento | Valor |
|---|---|
| Enlace | PDSCH downlink, 1 capa, 1 antena de recepción (2 previsto) |
| Numerología | CP-OFDM, SCS 30 kHz, slot de 14 símbolos (0,5 ms), CP normal NR (símbolo 0 de cada slot con CP largo) |
| Portadora | 7 GHz |
| Ancho de banda | 20 MHz (51 PRB, FFT 1024) y 100 MHz (273 PRB, FFT 4096) |
| MCS (tabla 1 de TS 38.214) | índices 4 (QPSK, R ≈ 0,30), 13 (16QAM, R ≈ 0,48) y 20 (64QAM, R ≈ 0,55) |
| Codificación | DL-SCH de TS 38.212: CRC, segmentación, LDPC BG1/BG2, rate matching rv0 (con repetición si E_r > N_cb), intercalado de bits, scrambling PDSCH |
| DMRS | Tipo 1, mapeo tipo A, puerto 1000; front-loaded {2}, `pos1` {2, 11} y `pos3` {2, 5, 8, 11}; 2 grupos CDM sin datos (los símbolos DMRS no llevan datos) y DMRS a +3 dB |
| PDSCH | Los 14 símbolos del slot (sin región PDCCH) |
| Canal | CDL-C de TR 38.901 (base), CDL-A/D y otros para robustez; delay spread de 100 ns; antenas omni; aplicado en el dominio del tiempo (incluye ICI) |
| Doppler a 7 GHz | 778 Hz (120 km/h), 2269 Hz (350), 3241 Hz (500), 6481 Hz (1000); fD·T_sym = 0,03 / 0,08 / 0,11 / 0,22 |
| Receptor | Demodulación OFDM, estimación, MRC, LLR exactos (APP), BP LDPC flooding de 20 iteraciones como máximo |
| Métrica | BLER de CB (y de TB); SNR necesaria para BLER de CB = 10 % |

Parámetros de TB resultantes (con `pos1`; un TB por slot) [M, tests]:

| BW | MCS | TBS | CB/slot | L_C (símbolos) |
|---|---|---|---|---|
| 20 MHz | QPSK | 4352 | 1 | 12 |
| 20 MHz | 16QAM | 14088 | 2 | 6 |
| 20 MHz | 64QAM | 24576 | 3 | 4 |
| 100 MHz | QPSK | 23568 | 3 | 4 |
| 100 MHz | 16QAM | 75792 | 9 | 1,3 |
| 100 MHz | 64QAM | 131176 | 16 | 0,75 |

**L_C** es la duración de un **code block** con frequency-first, no la del
codeword NR, que ocupa siempre el slot entero.

## 4. Mapeo de los CB sobre la rejilla

El mapeo es una permutación de los símbolos modulados sobre los RE de datos:

- **frequency-first**: orden NR (TS 38.211 §7.3.1.5): primero subportadora, luego
  símbolo. Cada CB ocupa ~L_C símbolos consecutivos.
- **time-first**: dentro de la ventana, primero símbolo y luego subportadora.
  *Problema detectado [M]*: cada CB queda en una franja estrecha de
  subportadoras y pierde diversidad en frecuencia. Con CSI perfecta a 120 km/h
  **pierde hasta 1,6 dB** frente a frequency-first.
- **time-first con intercalado en frecuencia**: time-first recorriendo las
  subportadoras con un intercalador fila-columna (columnas = nº de CB de la
  ventana). Conserva las dos diversidades.
- **aleatorio**: permutación con semilla fija dentro de la ventana. Rinde igual
  que el anterior en todos los casos medidos.

**Ventanas de interleaving por grupos de CB enteros [S]**: se agrupan CB
consecutivos mientras su extensión con frequency-first quepa en P símbolos, y
solo se permuta dentro del grupo. Si la ventana se cortara cada P símbolos fijos,
un CB podría quedar partido entre dos ventanas y su latencia llegaría a ~2P + g.
Un test lo muestra. Las ventanas pueden abarcar varios slots (P = 28 = dos slots),
cosa que NR no hace.

## 5. Modelo de latencia

Magnitudes en símbolos OFDM, sin tiempo de cómputo.

- Campo receptivo temporal de la CNN R y futuro máximo h = (R − 1)/2. Red de la
  Tabla IV (Bilbao et al.): kernels 9-5-5, R = 17, h = 8.
- Futuro realmente esperado: **g = max(min(h, L_img − pos), g_piloto)** [S].
  `pos` va de 1 a L_img. g_piloto es la espera hasta el siguiente DMRS necesario
  para interpolar; con g_piloto = 0 se recupera el modelo original.
- Latencia **D = P + g**. Referencia deslizante sin interleaving: D0 = L_C + h. El
  interleaving no empeora la referencia si P + g ≤ L_C + h.
- Modo por bloques (imágenes alineadas de L_I símbolos y codewords de L_C):
  espera_j = ⌈j L_C / L_I⌉ L_I − j L_C, con j = 1..n y n = mcm(L_I, L_C)/L_C.

Comprobaciones del modelo [M, tests]:

- Modo por bloques (imagen, codeword → espera máxima, media): (14, 14) → (0, 0);
  (7, 14) → (0, 0); (14, 7) → (7, 3,5); (14, 10) → (12, 6); (10, 14) → (8, 4);
  (14, 2) → (12, 6).
- Tabla IV, modo deslizante, L_C = 2: D0 = 10. Para pos = 14, 11, 7 y 6 salen
  g = 0, 3, 7 y 8, y P máxima sin coste = 10, 7, 3 y 2.
- Latencia **medida en la cadena**, CB a CB (t_dec − t_ready, con t_ready el
  inicio de la ventana de interleaving): coincide con P_eff + g y nunca supera
  P + g. Un CB partido por un símbolo DMRS ocupa más tiempo que su L_C nominal
  (efecto de segundo orden que el modelo ignora).
- g_piloto máximo según el patrón: 13 (front-loaded), 8 (`pos1`) y 4 (`pos3`).
- Con LS e interpolación entre slots, un CB intercalado en un slot tiene que
  esperar al DMRS del slot siguiente: **D = 17 con P = 14 y D = 31 con P = 28**.
  Con frequency-first, D media va de 9,5 a 13,5 según el patrón
  (`results/step5_gpilot.csv`).

## 6. Metodología de simulación

### 6.1 Implementación (Sionna 2.2.1, PyTorch)

Bloques reutilizados de Sionna: CRC, codificador y decodificador LDPC 5G,
intercalador de bits, scrambler, QAM, modulador y demodulador OFDM, TBS y
segmentación, y generadores TDL/CDL.

Desviaciones necesarias, todas validadas [S + M]:

1. **Repetición en el rate matching.** Con QPSK R = 0,30, TS 38.212 exige BG1 y
   E_r supera el circular buffer en ~9 %. Sionna no lo admite, así que el buffer
   se lee de forma cíclica y en recepción se suman los LLR repetidos. En los casos
   sin repetición la salida es idéntica bit a bit a la de `TBEncoder`. Con BG2
   (`pos3`, QPSK) se usa el buffer completo.
2. **Decodificación por CB**: se compara cada CB con el transmitido (genio).
   `TBDecoder` solo da el CRC del TB.
3. **Decodificador BP propio en numba**: mismo algoritmo que `LDPC5GDecoder`
   (sum-product, flooding, 20 iteraciones y LLR recortados a 20), con parada
   anticipada cuando se cumple el síndrome. Da decisiones idénticas en 600 CB de
   la zona de caída y es ~10 veces más rápido en CPU.
4. **Canal por trayectos**: y(t) = Σ_p a_p(t)·x(t − τ_p). a_p(t) se genera a
   fs/16 y se interpola; el retardo fraccionario se aplica en frecuencia. Es el
   límite de `cir_to_time_channel` + `ApplyTimeChannel` de Sionna al ampliar la
   sinc: −59 dB de diferencia con ±200 taps y −73 dB frente a la convolución
   exacta. Usa O(P·N) de memoria, lo que hace viable 100 MHz.
5. **CSI perfecta con ICI**: canal medio de cada símbolo (media de a_p(t) sobre
   la ventana FFT), que es exactamente el término diagonal de la matriz de ICI. La
   ICI se mide (Y − H̄X sin ruido) y su potencia por símbolo se suma al ruido de
   los LLR. ICI medida con CDL-C: −22 dB a 500 km/h y −14 dB a 1000 km/h.
6. **Ruido añadido en frecuencia** tras la FFT unitaria, que es estadísticamente
   equivalente, y SNR = Es/N0 por RE de datos.
7. **Comparación pareada**: todos los mapeos de una configuración ven el mismo
   canal y el mismo ruido. La diferencia entre mapeos tiene mucha menos varianza
   que la SNR absoluta (repetibilidad de la SNR absoluta: ~0,1 dB).

### 6.2 Estimadores clásicos

- **LS**: LS en DMRS, interpolación lineal en frecuencia y en tiempo (entre
  slots).
- **LMMSE separable** (frecuencia y luego tiempo), con el mismo esquema que
  `LMMSEChannelEstimator` de Sionna, pero **con latencia controlada**: el filtro
  temporal usa 2 DMRS pasados y f DMRS futuros. El de Sionna usa todos los
  pilotos de la rejilla, también los futuros.
  - *Ideal*: covarianza en frecuencia y correlación temporal estimadas del propio
    canal (cota de un estimador lineal clásico).
  - *Robusto*: PDP uniforme en el CP y Jakes con fD conocido.
  - Detalles validados: con 4 DMRS pasados el filtro quedaba mal condicionado
    (pesos de ~30), por lo que se fijaron 2 más una carga diagonal mínima.
    Calcular las estadísticas no altera la secuencia aleatoria. La covarianza
    temporal se proyecta a semidefinida positiva (commit `68566a9`).
- Las estadísticas de ruido e ICI se suponen conocidas por todos los
  estimadores [S].

### 6.3 Validación (tests automáticos)

Identidad del mapeo, orden de TS 38.211 frente a `ResourceGridMapper` de Sionna,
TBS y segmentación (casos calculados a mano), CP, DMRS, códec bit a bit,
decodificador frente al de Sionna, canal frente a Sionna y a la convolución
exacta, ausencia de ICI con canal estático, BLER en AWGN frente a la referencia de
Sionna, BLER igual para todos los mapeos con canal estático plano, modelo de
latencia (modo por bloques y Tabla IV), latencia medida, LS, y LMMSE (no peor que
LS, causalidad respecto a los DMRS futuros, RNG intacto).

## 7. Resultados

### 7.1 Techo de diversidad con CSI perfecta (paso 3)

Ganancia en SNR al 10 % de BLER de CB del mapeo aleatorio frente a
frequency-first, con CDL-C y 1 antena [M, `results/step3_snr_at_10pct.md`]:

| Caso | L_C | P | 120 km/h | 350 km/h | 500 km/h | 1000 km/h |
|---|---|---|---|---|---|---|
| 20 MHz QPSK | 12 | 28 | 0,41 | 0,62 | 0,79 | 0,72 |
| 20 MHz 16QAM | 6 | 14 / 28 | 0,17 / 0,60 | 0,26 / 0,94 | 0,37 / 1,15 | 0,68 / 1,27 |
| 20 MHz 64QAM | 4 | 14 / 28 | 0,15 / 0,50 | 0,82 / 1,33 | 1,21 / 1,81 | — |
| 100 MHz QPSK | 4 | 14 / 28 | 0,07 / 0,41 | 0,41 / 0,85 | 0,42 / 0,96 | 0,61 / 1,07 |
| 100 MHz 16QAM | 1,3 | 14 / 28 | 0,16 / 0,30 | 0,54 / 0,86 | 0,71 / 1,12 | 1,50 / 1,82 |

Conclusiones [M]:

- **P manda**: con P = 7 no hay ganancia (≤ 0,1 dB). La ganancia crece con P (de 14
  a 21 y a 28) y con la velocidad.
- **El orden de modulación importa** (64QAM, tasa más alta, gana más). L_C importa
  menos de lo esperado: a 100 MHz cada CB ya tiene mucha diversidad en frecuencia.
- **Time-first puro** pierde a velocidad baja (hasta −1,6 dB a 120 km/h) y gana
  poco a velocidad alta. Aleatorio ≈ time-first con intercalado en frecuencia.
- Por debajo del 10 % de BLER la ganancia es mayor (curvas más empinadas).

### 7.2 Estimadores clásicos (paso 5)

20 MHz 16QAM, CDL-C; SNR al 10 % (frequency-first / aleatorio) o, si no se
alcanza, BLER a 20 dB [M, `results/step5_summary.csv`]:

| v | DMRS | P | LS | LMMSE ideal f=1 | LMMSE ideal f=2 | LMMSE ideal f=3 |
|---|---|---|---|---|---|---|
| 120 | `pos3` | 14 | 12,53 / 12,34 | 11,55 / 11,40 | 11,49 / 11,36 | 11,47 / 11,33 |
| 350 | `pos3` | 14 | 15,64 / 14,57 | 13,16 / 11,83 | 11,82 / 11,23 | 11,49 / 10,99 |
| 350 | `pos3` | 28 | 15,96 / 13,80 | 13,52 / 11,37 | 11,90 / 10,47 | 11,56 / 10,40 |
| 350 | `pos1` | 14 | suelo ~61 % | suelo ~57 % | suelo ~45 % | suelo ~46 % |
| 500 | `pos3` | 14 | suelo ~32 % | suelo ~15 % | 14,28 / 13,77 | 12,72 / 11,99 |
| 500 | `pos3` | 28 | suelo ~30 % | suelo ~10-16 % | 14,65 / 12,57 | 12,91 / 11,35 |
| 500 | `pos1` | — | suelo ~93 % | suelo ~99 % | — | — |
| 500 | front-loaded | — | suelo ~98 % | — | — | — |

Referencia con CSI perfecta (20 MHz 16QAM, P = 14 / 28, frequency-first →
aleatorio): 11,4 → 10,8 dB a 120 km/h, 11,2 → 10,3 a 350 y 11,4 → 10,2 a 500.

Conclusiones [M]:

- **LS con interpolación lineal no sirve a ≥ 350 km/h a 7 GHz.** Su error sin
  ruido (NMSE) es de −56, −40, −23/−27 y −5/−9 dB a 0, 30, 120 y 500 km/h
  (`pos1`/`pos3`). La causa es la interpolación lineal en tiempo: a 500 km/h la
  fase gira ~2,2 rad entre DMRS separados 3 símbolos [razonamiento S, tendencia M].
  No es un fallo de la cadena.
- **`pos1` y front-loaded no son viables a ≥ 350 km/h** con ningún estimador
  clásico. El espaciado de los DMRS es demasiado grande frente al tiempo de
  coherencia (3,7 símbolos a 500 km/h). A esas velocidades se necesita `pos3`.
- **LMMSE ideal a 120 km/h ≈ CSI perfecta** (+0,1 dB). A 500 km/h necesita f ≥ 2
  DMRS futuros para llegar al 10 %. Cada DMRS futuro cuesta ~3 símbolos de
  latencia y mejora el NMSE de −14,4 dB (f = 1) a −17,3, −18,4 y −20,2 dB (f = 2,
  3, 4) a 500 km/h, `pos3` y 20 dB. **Es el compromiso latencia del estimador
  frente a interleaving en versión clásica.**
- **El interleaving gana más con estimación imperfecta**: a 350 km/h con LMMSE
  f = 1 y P = 28, 13,52 → 11,37 dB (2,2 dB), frente a ~0,9 dB con CSI perfecta.
  Con f = 2 y P = 28 la ganancia es de 1,4 dB. El interleaving reparte los
  símbolos mal estimados entre CB.
- El LMMSE robusto queda 0,1-0,7 dB por detrás del ideal donde ambos funcionan.

### 7.3 Comparación a igual latencia, con CNN (pasos 6-7)

*Hecho en el repositorio fuera de esta conversación; aquí solo se resume, sin
revisar en detalle (ver README, `results/snr_vs_latency_best.md`,
`figures/snr_vs_latency.png`).* Mejor configuración por estimador con D ≤ 14 y
D ≤ 28; 20 MHz 16QAM, `pos3`; SNR al 10 % en dB:

| v | D ≤ | CSI perfecta | LS | LMMSE ideal | LMMSE robusto | ResNet | U-Net | SRCNN |
|---|---|---|---|---|---|---|---|---|
| 350 | 14 | 10,81 | 15,64 | 11,68 | 12,01 | 11,42 | 11,46 | 11,78 |
| 350 | 28 | 10,31 | 13,53 | 10,84 | 10,96 | 10,66 | 10,76 | 10,99 |
| 500 | 14 | 10,72 | — | 14,28 | 15,40 | 11,91 | 13,00 | 13,94 |
| 500 | 28 | 10,19 | — | 12,06 | 12,35 | 11,08 | 11,95 | 13,18 |

Lectura preliminar:

- A 500 km/h y D ≤ 14, la ResNet dilatada gana **2,4 dB** al LMMSE ideal y
  3,5 dB al robusto. Queda a 1,2 dB de la CSI perfecta. Con D ≤ 28 gana 1,0 dB al
  LMMSE ideal.
- A 350 km/h las ganancias son pequeñas (0,2-0,3 dB frente al LMMSE ideal).
- La mejor configuración de la CNN usa interleaving (P = 7 o 21) con g = 4-6, es
  decir, **reparte D entre los dos**: es el resultado central del artículo.
- A D ≤ 7 casi nada llega al 10 % salvo la CSI perfecta (y la ResNet con g = 0 a
  350 km/h).
- Las filas de la CNN a 100 MHz salen vacías porque, según el README, las CNN
  solo se entrenaron a 20 MHz. Hay que comprobarlo antes de redactar.
- Complejidad (`results/step7_complexity.md`): por slot de 20 MHz, la ResNet son
  ~7,5 GMAC (1,3 ms en GPU) y el LMMSE ~3 MMAC más ~270 MMAC para calcular los
  pesos. Es un argumento en contra de la CNN que hay que tratar en el texto.
- También hay pruebas con canales no vistos (CDL-B, CDL-E y otros delay
  spreads), Doppler erróneo y reentrenamiento con delay spread aleatorio
  (commits `e639109` a `139e75f`). Están sin resumir aquí.

## 8. Mensaje del artículo (propuesta)

1. A 7 GHz y ≥ 350 km/h, la estimación de canal, no la diversidad, es el cuello
   de botella. El LS de NR falla y el LMMSE necesita mirar 2-3 DMRS hacia delante.
2. Mirar hacia delante cuesta latencia, igual que intercalar. Con un presupuesto D
   fijo existe un reparto óptimo (g, P), que depende de la velocidad.
3. El interleaving vale más cuanto peor es la estimación (hasta ~2 dB frente a
   ~1 dB de techo de diversidad).
4. Una CNN aprovecha mejor el mismo futuro que el LMMSE: a 500 km/h y D ≤ 14
   gana 2,4 dB al LMMSE ideal, a ~7,5 GMAC por slot.

## 9. Puntos débiles y preguntas previsibles de los revisores

- **SCS de 30 kHz a 500-1000 km/h y 7 GHz**: fuera de lo que contempla NR. Hace
  falta una comparación con SCS de 60 kHz o una justificación [P].
- **P = 28 intercala entre slots/TB**: no es conforme a NR. Hay que presentarlo
  como propuesta para 6G y discutir su impacto en HARQ y en el procesado [S].
- **Estadísticas ideales** de ruido, ICI y SNR en todos los estimadores (y la SNR
  como entrada de la CNN). Hay un LMMSE robusto y una prueba de Doppler erróneo;
  falta una prueba de SNR mal estimada para la CNN.
- **Generalización de la CNN** a canales no vistos: hay resultados en el
  repositorio; hay que resumirlos [P].
- **1 antena de recepción**; 2 antenas estaban previstas [P].
- **Latencia sin tiempo de cómputo** [S]; la CNN añade 1,3 ms/slot en GPU.
  Hay que discutirlo.
- **Validación cruzada con otro simulador** (NeoRadium): descartada por ahora
  porque el canal está validado frente a Sionna y frente a la convolución exacta.
  Un revisor podría pedirla.
- **Un solo delay spread (100 ns) en los pasos 3 y 5**, y solo CDL-C.

## 10. Estructura propuesta

1. **Introducción**: alta velocidad a 7 GHz; latencia; estimación con CNN;
   interleaving; contribuciones.
2. **Modelo del sistema**: PDSCH, canal con ICI y receptor (sección 3).
3. **Mapeo de CB y modelo de latencia** (secciones 4 y 5), con la figura de la
   rejilla con los cuatro mapeos y la figura del reparto de D.
4. **Estimadores**: LS, LMMSE con f DMRS futuros, CNN con g futuros; complejidad.
5. **Metodología**: simulador, validación y estadística.
6. **Resultados**:
   - techo de diversidad (tabla 7.1 y una figura BLER-SNR, por ejemplo
     `figures/step3_20MHz_64QAM_v500.png`);
   - estimadores clásicos frente a velocidad y DMRS (tabla 7.2);
   - **figura central**: SNR al 10 % frente a D (`figures/snr_vs_latency.png`);
   - robustez: canales no vistos, Doppler erróneo y delay spread.
7. **Discusión**: conformidad con NR/6G, cómputo y limitaciones.
8. **Conclusiones.**

Revista: si la ventaja de la CNN se mantiene en robustez, artículo completo
(IEEE TVT o TCCN). Si no, carta (IEEE WCL o Communications Letters) centrada en
el modelo de latencia y en el interleaving con LMMSE.

## 11. Pendiente [P]

- Revisar y resumir los resultados de robustez de los pasos 6-7.
- SCS de 60 kHz (al menos un caso a 500 km/h).
- 2 antenas de recepción.
- CDL-A/D y otros delay spreads en los pasos 3 y 5.
- CNN a 100 MHz, o justificar por qué solo 20 MHz.
- BLER de TB y throughput, además del BLER de CB.
- Figuras finales con intervalos de confianza (`report_step3.py` ya los dibuja).

## 12. Referencias

- Bilbao, Iradier et al., "CNN-Aided Self-Interference Estimation for In-Band
  Full-Duplex Systems", IEEE TCCN, vol. 11, n.º 6, dic. 2025 (SRCNN, Tabla IV).
- 3GPP TS 38.211, 38.212 y 38.214; TR 38.901 (Release 19); TR 38.914 v1.0.0;
  TR 38.760-1 v0.8.0.
- J. Hoydis et al., "Sionna: An Open-Source Library for Next-Generation Physical
  Layer Research", arXiv:2203.11854.
- Código: https://github.com/eiradier/CNN_interleaving
