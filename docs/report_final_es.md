# Reply Transformer: Modelo Causal en Español

**Universidad Panamericana · Maestría en Ciencia de Datos** · Deep Learning · Dr. León Palafox · 6/12/2026

**Equipo:** José Alexander Romero Mitiaeva · Leonardo Kenji Minemura Suazo · Raúl Ruiz García

**Despliegue público:** https://reply-transformer.vercel.app/

## 1 · Resumen ejecutivo

El objetivo de este proyecto fue construir y entrenar desde cero un Transformer causal de **176,198,400 parámetros**, enseñarle español mediante preentrenamiento público sobre 8.4B tokens (donde B equivale a mil millones) y adaptarlo localmente mediante ajuste supervisado (SFT) y optimización directa por preferencias (DPO) para aprender el estilo personal de conversación del autor. El modelo entregado y seleccionado por defecto en el sitio público es el checkpoint final optimizado por preferencias de esta red (el sitio también permite comparar checkpoints anteriores del mismo proyecto, sin desplegar modelos externos), diseñado para responder en español coloquial por burbujas y con intención opcional.

> **Resultados del modelo final (DPO).** 1.0748 bits por byte (BPB) en 35 casos sintéticos sellados; **0/40 (0.0%) fallos graves en WA-40** (frente a 1/40, o 2.5%, tras SFT); aceptación de 27.5% en una sola muestra (55 de 200) y de 68.0% al elegir la mejor de ocho (17 de 25) sobre 25 × 8 = 200 generaciones; y 35.83% de cuota de victoria en 60 comparaciones ciegas de cuatro candidatos en KenjiBench-20.

El objetivo no se logró al 100 %: aunque la alineación por preferencias elimina los fallos graves observados tras SFT (0/40 en WA-40) a cambio de un ligero aumento de la entropía por byte, en conversación abierta el modelo todavía pierde el hilo y produce respuestas sin sentido con frecuencia (27.5 % de aceptación en una sola muestra), debido principalmente a limitaciones de cómputo y volumen de datos. El sitio web público quedó verificado en vivo sobre GPU en Modal sin contraseña ni registro, respondiendo en 259.19 ms de servidor (550.7 ms en navegador) en el segundo turno de prueba, con el contenedor ya activo.

## 2 · Datos y procedencia

La mezcla de datos responde directamente a la tarea conversacional. Los corpus web y enciclopédicos aportan gramática sólida y conocimiento general del español; los subtítulos y diálogos latinoamericanos acercan el registro al español coloquial mexicano; y los conjuntos locales depurados enseñan la voz personal, el ritmo de envío por burbujas y las preferencias de estilo. Ningún historial privado salió del equipo local hacia el entrenamiento público en la nube.

**Tabla 1.** Procedencia y volumen de los corpus. Las columnas A y B corresponden a las etapas públicas 1 y 2; los tokens disponibles incluyen delimitadores de documento y el consumo refleja el muestreo ponderado.

| Origen | Licencia | Documentos o ejemplos | Tokens disponibles | Tokens consumidos A / B | Rol |
|---|---|---:|---:|---:|---|
| FineWeb2-HQ ES (EPFL) | ODC-BY 1.0 | 4,320,265 | 3,740,000,127 | 3,740,170,240 / 1,138,112,512 | Gramática y semántica; repaso |
| Wikipedia ES | CC BY-SA 3.0 | 279,894 | 511,813,198 | 243,827,712 / 202,761,216 | Conocimiento |
| OpenAssistant 1 ES | Apache 2.0 | 11,138 hilos | 3,809,706 | 6,867,968 / 16,761,856 | Diálogo |
| OpenAssistant 2 ES | Apache 2.0 | 13,207 hilos | 5,181,123 | 9,189,376 / 22,796,288 | Diálogo |
| ChatSubs ES | CC BY-NC 4.0 | 9,934,482 escenas | 629,675,642 | — / 2,300,514,304 | Turnos coloquiales |
| MADLAD es-419 | ODC-BY 1.0 | 1,149,722 | 539,842,354 | — / 632,129,536 | Español regional |
| WildChat LatAm | ODC-BY | 9,872 diálogos | 19,760,433 | — / 86,945,792 | Conversación regional |
| WhatsApp v3 y v3.1 | Privado, sin licencia pública | 3,518 (v3) | 47,250 de respuesta (v3) | No aplica | Voz local |
| Persona sintética v2 | Uso restringido | 396 de entrenamiento | 6,387 de respuesta | No aplica | Escenarios personales |
| Preferencias v2 | Uso restringido | 1,445 pares | No documentado | No aplica | Alineación |

El consumo exacto del flujo público alcanzó 4,000,055,296 tokens en la etapa 1 (objetivo 4.0B) y 4,400,021,504 en la etapa 2 (objetivo 4.4B). Las licencias y atribuciones siguen las fichas de origen; MADLAD y WildChat se descargaron de su rama principal sin revisión fijada, y ChatSubs conserva la atribución de OpenSubtitles junto con su restricción no comercial.

## 3 · Preparación, particiones, sesgos y limitaciones

Cada entrada concatena los turnos previos etiquetados por hablante junto con una intención opcional, y el modelo predice la respuesta del autor objetivo en una o varias burbujas hasta emitir el símbolo de fin. Para codificar el texto utilizamos tokenización por pares de bytes (**Byte-BPE**, vocabulario de 8,192 símbolos), un esquema que parte de los bytes UTF-8 y agrupa las secuencias más frecuentes sin pérdida de caracteres. Así logra una compresión promedio de 3.820 bytes/token en texto web y de 2.409 en WhatsApp, preservando fielmente acentos, emoticonos y saltos entre burbujas.

Se aplicó normalización Unicode NFC y deduplicación exacta para evitar fugas entre entrenamiento y evaluación, bloqueando las huellas de 800 documentos de validación de FineWeb, 2,772 hilos reservados de OASST1 (validación y prueba) y 187,468 escenas reservadas de ChatSubs. En este último corpus la limpieza redujo 204,061 archivos de subtítulos a 134,614 películas y 9,934,482 escenas, mientras que WildChat pasó de 9,909 a 9,872 diálogos. En los datos privados de WhatsApp se separaron sesiones tras pausas mayores a 3 h y burbujas tras pausas mayores a 10 min, descartando avisos automáticos en japonés, archivos multimedia incompletos, marcadores problemáticos y ejemplos con exceso de relleno (> 12%). De 500 escenarios sintéticos generados, se aprobaron 468 (93.6%). Los datos reales de WhatsApp representaron además un reto doble: la ortografía informal o inconsistente tanto del autor como de sus interlocutores introduce ruido en el aprendizaje, y definir programáticamente dónde empieza y termina un episodio de conversación en mensajería asíncrona resulta difícil incluso con reglas de pausa temporal.

**Tabla 2.** Particiones y unidades de separación. El reparto de preferencias (1,297 entrenamiento y 148 validación sobre 1,445 pares, separados por grupo de conversación en WhatsApp y ejemplo de origen en sintéticos) proviene de documentación interna consolidada sin conciliación en un manifiesto agregado independiente.

| Corpus o evaluación | Entrenamiento | Validación | Prueba | Unidad |
|---|---:|---:|---:|---|
| FineWeb2-HQ | 4,320,265 | 800 | — | Documento |
| Wikipedia | 279,894 | — | — | Documento |
| OASST1 | 3,132 / 11,138 | 391 / 1,370 | 392 / 1,402 | Árbol / hilo |
| OASST2 | 13,207 | — | — | Hilo; exclusión de reservados OASST1 |
| ChatSubs | 9,934,482 | 500 | — | Separación por película |
| MADLAD | 1,149,722 | Excluida de origen | — | Documento |
| WildChat | 9,872 | — | — | Conversación |
| WhatsApp v3 | 3,518 ejemplos | 507 ejemplos | No verificada | Grupo de conversación |
| Persona sintética | 396 | 37 | 35 selladas | Escenario |
| Preferencias (1,445 pares) | 1,297 (doc.) | 148 (doc.) | — | Grupo de conversación (WhatsApp) y ejemplo de origen (sintético) |
| WA-Dev-40 | — | 40 | — | Evaluación real |
| KenjiBench-20 | — | 20 × 3 = 60 | — | Caso y semilla |
| Mejor de 8 | — | 25 × 8 = 200 | — | Caso y muestra |

La mezcla presenta sesgos que conviene explicitar. La etapa inicial contiene 99.6% de texto formal, y WildChat exhibe un marcado desequilibrio geográfico (México 2,363; Perú 2,053; Argentina 1,911; Venezuela 1,733; Chile 784; Ecuador 711; Bolivia 316; Cuba 1). Asimismo, la etapa 2 repite ChatSubs 3.65× y los corpus menores hasta 4.40×, lo que tiende a amplificar muletillas recurrentes; finalmente, la adaptación local captura el estilo de una sola persona y puede compartir sesgos con los escenarios sintéticos y con el juez automatizado. Además, existe un desajuste claro de dominio y vocabulario: incluso tras incorporar subtítulos y diálogos públicos, el texto de preentrenamiento refleja prosa web o guiones y no mensajería instantánea real ni el léxico cotidiano del autor, lo cual se refleja en la caída de compresión de 3.820 bytes/token en web a 2.409 en WhatsApp y en que el ajuste supervisado aporta solo 53,962 tokens de respuesta frente a 8.4B tokens públicos.

## 4 · Arquitectura del modelo y flujo de información

Elegimos un Transformer **solo-decodificador** frente a variantes solo-codificador (BERT) o codificador-decodificador (T5) porque la tarea genera respuestas autorregresivamente a partir del historial. Mediante **atención causal** sobre consultas, claves y valores (Q, K, V), cada posición atiende únicamente al contexto previo y al actual, nunca a tokens futuros. Su estructura apila 24 bloques idénticos (7,079,424 parámetros cada uno) con normalización previa Pre-RMSNorm (ε = 10⁻⁶), codificación posicional rotatoria RoPE (θ = 10,000), 12 cabezas de dimensión 64 y bloques SwiGLU (768 → 2,048 → 768); al compartir los embeddings de entrada y salida (8,192 × 768 = 6,291,456) y añadir la RMSNorm final (768), la red alcanza exactamente **176,198,400 parámetros**.

Ampliar la ventana de contexto de 256 a 1,024 tokens elevó la proporción de conversaciones cubiertas íntegramente sin truncamiento de 60.13% a 88.45% sobre 8,872 ejemplos (+28.32 puntos porcentuales). Todos los pesos se inicializaron aleatoriamente con una distribución gaussiana (σ = 0.02) y escalado residual en función de la profundidad.

**Figura 1.** Arquitectura causal, desglose de parámetros y flujo de entrada a respuesta.

## 5 · Procedimiento de entrenamiento

El entrenamiento se dividió en cuatro etapas secuenciales para mantener separada la fase pública en la nube de la adaptación privada en equipo local. Las dos primeras etapas optimizaron en paralelo la predicción del siguiente token mediante *teacher forcing* (calculando la pérdida sobre toda la secuencia a la vez): la etapa 1 construyó el dominio general del español y la etapa 2 desplazó la mezcla hacia el diálogo cotidiano conservando repaso de texto web. Ambas utilizaron un **calendario WSD** (calentamiento, meseta y descenso), donde la tasa de aprendizaje sube suavemente al principio, se mantiene constante durante la mayor parte del proceso y desciende con curva coseno al final para estabilizar la convergencia.

En el entorno local, el **ajuste supervisado (SFT)** adaptó el modelo al tono de respuesta enmascarando la pérdida sobre el historial y la intención, de modo que los gradientes se calculen exclusivamente sobre la respuesta del autor. Por último, la **optimización directa por preferencias (DPO)** entrenó con pares de respuestas elegidas y rechazadas para aumentar la probabilidad de las preferidas frente a las descartadas, incorporando un anclaje de verosimilitud respecto al modelo SFT para preservar fluidez y estabilidad.

**Figura 2.** Cuatro etapas y separación entre entrenamiento público en nube y adaptación privada local.

**Tabla 3.** Configuración de entrenamiento. Todas las fases emplearon el optimizador AdamW (β₁ = 0.9, β₂ = 0.95 y recorte de gradiente de 1.0); las etapas locales siguen los parámetros documentados de los entrenadores.

| Etapa y objetivo | Datos y lote efectivo | Tasa de aprendizaje y calendario | Regularización y selección | Equipo |
|---|---|---|---|---|
| 1 · Predicción siguiente token | 4.0B; 65,536 tokens por actualización | 3 × 10⁻⁴ a 3 × 10⁻⁵; WSD: calentamiento 1,000 pasos, meseta hasta 3.60B, descenso coseno final | Decaimiento 0.1; validación web y OASST | 1 NVIDIA L40S |
| 2 · Predicción conversacional | +4.4B; 65,536 tokens por actualización | 10⁻⁴ a 10⁻⁵; WSD: 500 pasos, meseta hasta 3.52B, descenso final | Decaimiento 0.1; validación conversacional y retención pública | 1 NVIDIA H100 |
| 3 · Supervisado | 4,096 ejemplos; 16 por lote; 256 actualizaciones | 3 × 10⁻⁵; calentamiento 5% y descenso coseno hasta 10% del máximo | Decaimiento 0.05; pérdida solo de respuesta; selección por BPB en WhatsApp | Apple M4 local |
| 4 · Preferencias | 1,445 pares totales (reparto doc. 1,297 / 148); lote de 16 pares | 10⁻⁵; calentamiento 10% y descenso coseno hasta 10% del máximo | Decaimiento 0.05; β = 2.0; anclaje de verosimilitud 0.5; paso 64, precisión 83.11% | Apple M4 local |

La etapa 1 completó 61,036 actualizaciones en 63,061.14 s activos (64,373.83 s totales, a 66,819.4 tokens/s), con un costo de USD 19.67 a USD 1.10/h, mientras que la etapa 2 ejecutó 67,139 actualizaciones. Como los 176.2M parámetros caben en una sola GPU con acumulación de gradientes (8 × 8 micro-lotes), se evitó la sobrecarga de comunicación del paralelismo distribuido multi-GPU (DDP). En SFT, la mezcla final depurada v3.1 reúne 4,096 ejemplos (53,962 tokens de respuesta) tras excluir 12 escenarios sintéticos antes de duplicar los restantes; los 3,518 ejemplos de WhatsApp v3 y los 396 sintéticos originales son previos a esa depuración y no deben sumarse al total. En DPO se utilizaron 1,445 pares en total, con un reparto documental 90/10 de 1,297 pares de entrenamiento y 148 de validación, separados por grupo de conversación en WhatsApp y por ejemplo de origen en los casos sintéticos.

## 6 · Resultados experimentales y comparación con referencias

Para medir el desempeño predictivo utilizamos **bits por byte (BPB)**, que indica cuánta información media necesita el modelo para codificar cada byte UTF-8 del texto real. Un valor más bajo refleja mejor ajuste probabilístico y permite comparar modelos con tokenizadores distintos, aunque no garantiza por sí solo naturalidad conversacional.

**Tabla 4.** Progresión experimental desde cero. Los guiones indican métricas no verificadas en esa partición (no valores cero); los prototipos iniciales usaron su propio conjunto de desarrollo reportado en el texto.

| Modelo y tokens | Contexto / vocabulario | Web 800 | OASST1 1,370 | ChatSubs 500 | WA 507 | Sintético 37 | Sellada 35 |
|---|---|---:|---:|---:|---:|---:|---:|
| 3.72M · 100M | 128 / 2K | — | — | — | — | — | — |
| 11.53M · 25M | 256 / 2K | — | — | — | — | — | — |
| 20.99M · 100M | 256 / 8K | 1.4295 | 1.1893 | — | — | — | — |
| 31.64M · 100M | 256 / 8K | 1.4138 | 1.1696 | — | — | — | — |
| 54.76M · 100M | 256 / 8K | 1.3809 | 1.1296 | — | — | — | — |
| 20.99M · 450M | 256 / 8K | 1.2879 | 1.0206 | — | — | — | — |
| 176.2M · 4.0B | 1,024 / 8K | 1.0143 | 0.7024 | 1.4330 | 2.1334 | 1.3862 | 1.4080 |
| 176.2M · +4.4B | 1,024 / 8K | 1.0039 | 0.7099 | 1.1378 | 2.1398 | 1.3703 | 1.3806 |
| 176.2M · SFT | 1,024 / 8K | — | — | — | 1.6038 | 0.9508 | 0.9828 |
| 176.2M · DPO final | 1,024 / 8K | — | — | — | 1.6909 | 1.0653 | 1.0748 |

Los pilotos iniciales obtuvieron BPB de desarrollo propio de 1.6707 (3.72M parámetros a 100M tokens) y 1.7764 (11.53M a 25M, frente a 1.8246 del piloto de 3.72M con los mismos 25M tokens). Con 100M tokens y vocabulario de 8K, escalar parámetros mejoró de forma consistente ambas particiones públicas; en cambio, al pasar al modelo de 176.2M los cambios simultáneos en datos, volumen y ventana de contexto impiden aislar únicamente el tamaño de la red.

La etapa 2 redujo el BPB en ChatSubs de 1.4330 a 1.1378 y mejoró ligeramente web (de 1.0143 a 1.0039), con una leve regresión en OASST1 (de 0.7024 a 0.7099). El ajuste supervisado (SFT) descendió a 1.6038 en WhatsApp y 0.9828 en la prueba sellada, pero conservó **1/40 (2.5%) fallos graves en WA-40**. Con DPO el BPB subió ligeramente a 1.6909 en WhatsApp y 1.0748 en la prueba sellada, pero los fallos graves en WA-40 bajaron a **0/40 (0.0%)**. En la evaluación de aceptación sobre 25 casos × 8 muestras (200 generaciones), DPO alcanzó 27.5% en una sola muestra (55 de 200; IC 95%: 15.0%–41.0%) y 68.0% al tomar la mejor de ocho (17 de 25); conviene recordar que la aplicación web devuelve únicamente una muestra por consulta.

Como referencia externa de diagnóstico (no desplegada), se evaluó el modelo preentrenado Qwen2.5-1.5B ajustado con LoRA (1.54B parámetros totales; 10.55M entrenables; 8.8× mayor que nuestra red). En **60 comparaciones ciegas de cuatro candidatos en KenjiBench-20** (20 casos × 3 semillas), las cuotas de victoria fueron: SFT propio, 28.33%; DPO propio, 35.83% (21 victorias en solitario y 1 empate compartido; IC 95%: 23.31%–48.33%); Qwen base sin ajuste, 0.00%; y Qwen con LoRA, 35.83%. Nuestro SFT superó al comparador en WhatsApp (1.6038 frente a 1.6376) y nuestro DPO lo aventajó en la mejor de ocho muestras (68.0% frente a 48.0%), mientras que Qwen con LoRA lideró el BPB sellado (0.9223 frente a 1.0748) y la tasa de victoria sellada con una semilla (45.71% frente a 34.29%). El modelo entregado y seleccionado en la demostración es el checkpoint final de nuestro Transformer de **176,198,400 parámetros** entrenado desde cero; el sitio también permite comparar checkpoints anteriores del mismo proyecto, sin desplegar el modelo externo.

**Figura 3.** Escalamiento público, evolución de predicción y brecha entre una y ocho muestras.

## 7 · Despliegue y uso de la aplicación web

**Aplicación:** https://reply-transformer.vercel.app/

La aplicación web alojada en **Vercel** permite introducir turnos de conversación y una intención opcional directamente desde el navegador, sin registro ni instalación, generando la respuesta token a token en una o varias burbujas mediante caché incremental de claves y valores (caché KV). Un intermediario en servidor conecta la interfaz con el servicio de inferencia desplegado en **Modal** sobre una GPU sin servidor **NVIDIA L4** (1 contenedor máximo, hasta 8 peticiones concurrentes, límite de 120 s y escala a cero tras 180 s de inactividad), donde residen los pesos completos del modelo. El sistema rechaza entradas vacías o compuestas solo por espacios y limita cada petición a 2,000 caracteres por burbuja, 12 burbujas por turno, 40 turnos y 65,536 bytes totales, informando claramente cualquier error.

> **Verificación pública en vivo (6/12/2026).** El sitio abrió sin contraseña ni cuenta con el modelo final activo en GPU CUDA (huella 513ebfeb921a; respuesta de salud en 266.3 ms con contenedor activo). En pruebas de entradas inválidas, los mensajes vacíos o solo con espacios deshabilitaron el envío, una semilla negativa (-1) mostró alerta preservando el borrador y una solicitud vacía en servidor devolvió código HTTP 422. En un diálogo ficticio de dos turnos en español, el primer turno (*«Oye a qué hora quedamos siempre? A las 7 o a las 8?»* → *«Sí, nos vemos a las 7»*, 1 burbuja, 7 tokens, 89 tokens de entrada) tardó **1,337.56 ms** en Modal (**1,646.9 ms** en navegador), y el segundo turno en caliente (*«Va, perfecto, entonces nos vemos a las 7 cerca del café»* → *«Va, perfecto»* / *«ahí nos vemos»*, 2 burbujas, 9 tokens, 125 tokens de entrada) tardó **259.19 ms** en Modal (**550.7 ms** en navegador). Durante esta sesión el contenedor GPU ya estaba activo; tras 180 s de inactividad, una primera solicitud en frío suma el arranque del contenedor en Modal.

**Figura 4.** Aplicación web pública en Vercel conectada a GPU NVIDIA L4 en Modal, ejecutando una conversación ficticia de dos turnos en español con el modelo final de 176.2M parámetros.

## 8 · Limitaciones, ética, privacidad y referencias

El proyecto no alcanzó al 100 % su meta de conversar con el estilo del autor de forma confiable: en diálogo abierto el modelo aún pierde el hilo o genera respuestas con poco sentido, atribuible sobre todo a las restricciones de cómputo, escala de datos, desajuste entre el texto público de preentrenamiento y el vocabulario real de mensajería del autor, y ruido propio de WhatsApp (ortografía irregular del autor y sus contactos, y fronteras de episodio difíciles de segmentar programáticamente). En evaluación, no dispone todavía de una prueba sellada con conversaciones reales verificadas (la prueba sellada actual consta de 35 casos sintéticos), la aceptación en un solo intento es de 27.5% y el conteo de 0/40 (0.0%) fallos graves se mide sobre una muestra finita (WA-40). En datos y entrenamiento, la adaptación reproduce el estilo de un único hablante con posible sesgo compartido entre los escenarios sintéticos y el juez automatizado, las descargas de MADLAD y WildChat no fijaron una revisión inmutable, el reparto de preferencias (1,297 / 148 sobre 1,445 pares) proviene de documentación interna sin manifiesto agregado independiente y la etapa 2 presentó una ligera regresión en OASST1 (de 0.7024 a 0.7099).

Todos los datos privados se limpiaron y procesaron localmente sin subir historiales de conversación a la nube pública. Aun así, publicar pesos adaptados a datos personales conlleva riesgo residual de memorización; por ello, el despliegue se limita a fines académicos con ejemplos ficticios, exige supervisión humana antes de cualquier uso y se retirará al concluir la evaluación.

### Referencias

EPFL. FineWeb2-HQ (ODC-BY 1.0). https://huggingface.co/datasets/epfml/FineWeb2-HQ

Wikimedia. Wikipedia en español (CC BY-SA 3.0). https://huggingface.co/datasets/wikimedia/wikipedia

OpenAssistant. OASST1 y OASST2 (Apache 2.0). https://huggingface.co/datasets/OpenAssistant/oasst1 · https://huggingface.co/datasets/OpenAssistant/oasst2

ChatSubs. Subtítulos en español (CC BY-NC 4.0). https://zenodo.org/records/8220853

Ugiat. MADLAD-400, español latinoamericano (ODC-BY 1.0). https://huggingface.co/datasets/Ugiat/madlad-400-es_419-sentences

David735. WildChat LatAm (ODC-BY). https://huggingface.co/datasets/david735/wildchat-latam-conversaciones

Vaswani et al. (2017). Attention Is All You Need. https://arxiv.org/abs/1706.03762

Su et al. (2021). RoFormer: Enhanced Transformer with Rotary Position Embedding. https://arxiv.org/abs/2104.09864

Zhang y Sennrich (2019). Root Mean Square Layer Normalization. https://arxiv.org/abs/1910.07467

Shazeer (2020). GLU Variants Improve Transformer. https://arxiv.org/abs/2002.05202

Rafailov et al. (2023). Direct Preference Optimization. https://arxiv.org/abs/2305.18290

Sennrich, Haddow y Birch (2016). Neural Machine Translation of Rare Words with Subword Units. https://arxiv.org/abs/1508.07909
