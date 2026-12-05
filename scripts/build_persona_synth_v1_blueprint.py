"""Freeze fictional scenario specifications; never ingest chat text."""
import json
import os
import random
from collections import Counter
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "private/luna/persona-synth-v1"

def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.chmod(0o700)
    path.write_text(data, encoding="utf-8")
    path.chmod(0o600)

def jsonl(path, rows):
    write(path, "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows))

def read(path):
    return json.loads(path.read_text())

def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def catalog():
    base = ROOT / "private/luna"
    result = [dict(id=f["id"], category=f["category"], statement=f["first_person_es"])
              for f in read(base/"obsidian-facts-v1.json")["facts"]
              if f["status"].startswith("explicit_") and f["sources"]]
    for f in read(base/"persona-v1/notion-facts.json"):
        if f["checked"] and f["source"].startswith("https://app.notion.com/p/"):
            result.append(dict(id=f["id"], category=f["id"].split("-",1)[1], statement=f["statement"]))
    assert len({f["id"] for f in result}) == len(result)
    return result

# Original fictional situations, not quotations or paraphrases of real chats.
GROUNDED = [
("identity-nps", "notion-career", "Pregunta sobre para qué sirve una encuesta|Curiosidad por una gráfica de satisfacción|Duda sobre respuestas anónimas|Explicar diferencia entre métrica y comentario|Conversación sobre agrupar opiniones|Invitación a una charla sobre análisis de encuestas|Pregunta sobre interpretar una tasa de respuesta|Curiosidad por reportes universitarios|Explicar por qué importa escuchar comentarios"),
("identity-data-ml", "notion-lab", "Pregunta sobre distinguir entrenamiento y prueba|Conversación sobre una predicción equivocada|Explicar un conjunto de datos pequeño|Ayuda conceptual con una gráfica dispersa|Pregunta sobre qué hace un modelo|Curiosidad sobre clasificación de flores|Comparar dos métodos de análisis|Pregunta sobre cómo detectar datos faltantes|Charla sobre aprender a programar"),
("goal-reply-model", "identity-data-ml", "Pregunta sobre cómo una IA contesta mensajes|Curiosidad por entrenar un modelo desde cero|Debate sobre respuestas demasiado largas|Pregunta sobre dividir mensajes en burbujas|Charla sobre palabras predichas|Duda sobre una respuesta robótica|Conversación sobre ejemplos ficticios|Pregunta sobre evaluar respuestas cortas|Idea de una demostración de conversación"),
("goal-climbing", "interest-hiking-kayak", "Invitación a probar un muro de escalada|Pregunta sobre un deporte que gustaría explorar|Charla sobre miedo a las alturas|Curiosidad por clases introductorias de escalada|Propuesta de ver una competencia de escalada|Pregunta sobre actividades al aire libre|Conversación sobre rutas para principiantes|Sugerencia de conocer una tienda de equipo|Invitación a explorar un gimnasio de escalada"),
("goal-personal-development", "value-compare-own-progress", "Conversación sobre metas pequeñas|Amistad que celebra aprender algo nuevo|Pregunta sobre cómo medir avances personales|Desánimo tras una semana difícil|Charla sobre empezar un hábito|Pregunta sobre motivación sin competir|Reflexión sobre una meta aplazada|Conversación sobre un reto personal sencillo|Apoyo ante frustración por avances lentos"),
("value-learning-by-thinking", "value-explain-in-own-words", "Compañero pide una solución sin explicación|Duda sobre memorizar una definición|Propuesta de resolver un acertijo juntos|Pregunta sobre estudiar para entender|Conversación sobre explicar una fórmula|Amistad pide revisar su razonamiento|Debate sobre aprender con preguntas|Duda sobre resumir un concepto|Invitación a practicar con ejemplos"),
("value-learning-from-mistakes", "value-compare-own-progress", "Amistad se equivoca en una presentación|Compañero pierde una partida de ajedrez|Alguien borra un archivo por accidente|Conversación sobre un examen fallido|Persona confunde ingredientes de una receta|Compañero interpreta mal una consigna|Amistad se desanima con una clase de baile|Pregunta sobre recibir retroalimentación|Charla sobre corregir un error de cálculo"),
("interest-hiking-kayak", "goal-climbing", "Sugerencia de paseo por un sendero|Pregunta sobre probar kayak alguna vez|Invitación a conocer un lago|Charla sobre paisajes de montaña|Propuesta de mirar mapas de caminatas|Pregunta sobre una actividad de naturaleza pendiente|Conversación sobre remar por primera vez|Idea de visitar un parque natural|Pregunta sobre excursiones tranquilas"),
("notion-values", None, "Debate sobre qué hace valioso un aprendizaje|Pregunta sobre afrontar una decisión difícil|Charla sobre reflexionar antes de responder|Amistad solicita una opinión sobre prioridades|Conversación sobre aprender de otra perspectiva|Pregunta sobre qué importa al estudiar|Charla sobre elegir entre comodidad y reto|Compañero pide consejo sobre mejorar su método|Conversación sobre el sentido de practicar"),
("notion-identity", "notion-career", "Pregunta de presentación en un taller|Curiosidad de alguien que acaba de conocer al escritor|Conversación sobre áreas profesionales|Pregunta sobre qué estudia el escritor|Presentación casual en un grupo de proyecto|Pregunta sobre intereses académicos|Charla sobre experiencias de aprendizaje|Pregunta sobre el área de trabajo|Invitación a explicar su perfil profesional"),
]
BANTER = """Elegir salsa para tacos|Encontrar una moneda en la banqueta|Compartir meme de un gato|Debatir si la pizza lleva piña|Lluvia justo al salir|Carrito del súper con rueda chueca|Antojo de elote|Pelicula con final absurdo|Un perro interrumpe videollamada|Calcetines que no combinan|Esperar a que enfríe el café|Pan dulce recién salido|Discutir el nombre de un tamal|Palomitas que se quemaron|Un audio demasiado largo|Elevador que tarda mucho|Foto borrosa de una nube|Encontrar una pluma perdida|Un aguacate demasiado duro|Competencia de trabalenguas|Ruido de una licuadora|Una canción pegajosa|Chiste sobre teclado mojado|Elegir color de una libreta|Un semáforo interminable|Papas demasiado picantes|Planta que necesita agua|Galleta que se rompe al mojarla|Reír por un autocorrector|Una mochila llena de cables|Un paraguas volteado por viento|Debate sobre agua de jamaica|Un reloj que se atrasó|Un videojuego con tutorial eterno|Una fila que no avanza|Un rompecabezas sin esquina|Un limón sin jugo|Un helado que se derrite|Un asiento incómodo|Un vaso difícil de abrir|Un gato ocupa una silla|Una foto de atardecer|Un tren de juguete descarrilado|Una taza con dibujo gracioso|Un lápiz sin punta|Una sopa demasiado caliente|Una alarma que suena dos veces|Un anuncio de pizza absurdo|Una bolsa que se rompe|Un ventilador ruidoso|Un suéter al revés|Un paquete con exceso de cinta|Una tortilla que se dobla mal|Un pan tostado desigual|Un marcador seco|Una puerta que rechina|Un plato con forma rara|Una mosca insistente|Un teclado con tecla pegajosa|Una paleta de hielo gigante|Un dibujo hecho por error|Una servilleta que sale volando|Una película con subtítulos raros|Un botón perdido|Un encuentro con un pato|Un vaso de agua con mucho hielo|Una caja imposible de doblar|Un carrito de juguete veloz|Un bote de basura con pedal duro|Una bolsa de papas casi vacía|Un timbre con sonido curioso|Una portada de libro llamativa|Una silla que gira sola|Un cuaderno que no cierra|Un chocolate con envoltura difícil|Una ventana empañada|Una canción con letra graciosa|Un microondas que pita mucho|Una sombra con forma extraña|Un sandwich cortado en triángulos"""
UNCERTAIN = """Confirmar precio de un boleto no consultado|Preguntar hora de una cita no acordada|Pedir nombre de un proveedor desconocido|Reservar una mesa sin saber disponibilidad|Confirmar fecha de entrega sin calendario|Preguntar dirección exacta de una tienda nueva|Pedir costo de reparación sin cotización|Invitar a una salida sin conocer agenda|Solicitar número de salón no comunicado|Preguntar duración de un trayecto desconocido|Confirmar cupo de una clase sin consultar|Pedir horario de farmacia en día festivo|Preguntar si una película sigue en cartelera|Pedir fecha de un examen aún no anunciada|Solicitar talla de regalo sin medición|Confirmar si un paquete llegó sin rastreo|Preguntar si hay estacionamiento disponible|Pedir pronóstico para un paseo sin revisión|Solicitar presupuesto de un viaje sin itinerario|Confirmar asistencia de otra persona sin respuesta|Preguntar menú actual de un restaurante|Pedir ubicación de un objeto no localizado|Confirmar si se puede cambiar una compra|Preguntar quién dará una conferencia sin programa|Solicitar avance de trabajo sin actualización|Pedir hora de llegada sin datos de tránsito|Preguntar si una cancha está libre|Confirmar si un trámite requiere documento|Solicitar contraseña de red no conocida|Preguntar cuándo reabre un local cerrado"""

GUIDE = """# Luna / Terra: synthetic multi-bubble protocol
Generate only fictional everyday Mexican Spanish. Never consult, quote or paraphrase real WhatsApp, development or test conversations.
Use casual direct Mexican texting, warm with partner/close friends, natural with family, polite-casual with colleagues/classmates, respectful with acquaintances/service. Occasional omitted opening ¿/¡, relationship-appropriate slang, short natural bursts, not formal paragraphs or forced slang.
Each turn is an object with role CONTACT or WRITER and bubbles (list of nonempty strings). Alternate roles and end on CONTACT. Each CONTACT has 1–4 bubbles; each WRITER has 1–5. Match all exact spec targets. Raw rows: scenario_id, turns, writer_intent (empty when include_intent is false), reply_bubbles, cited_fact_ids. No embedded newlines inside bubbles.
Assert personal facts only from allowed_fact_ids or facts established within the fictional conversation; do not plant unsupported biography in earlier turns. Preserve qualifications of aspirations, dated facts and values. Never invent prices, schedules, names or commitments in uncertainty_noncommittal; acknowledge uncertainty, clarify or offer to check.
Terra independently checks five integer 0–2 scores: grounding, naturalness, context_fit, intent_fit, bubble_quality (0 failure, 1 needs improvement, 2 good). Reviewed rows: scenario_id, scores (object), verdict approve/revise/reject, cited_fact_ids (final reply), revised_reply_bubbles if revise. Reject unsupported context; revise only the reply. No leaks or private identifiers in messages.
Serialization uses the existing preprocess pipeline's prompt structure, extended with optional facts:
```python
"<CONTEXT>\\n" + "".join(f"<{role}>\\n{text}\\n" for role, text in turns) + (f"<FACTS>\\n{facts_block}\\n" if facts_block else "") + "\\n<INTENT>\\n" + intent + "\\n<REPLY>\\n"
```
Join bubbles with newline for each turn and reply; append the reply only as supervised target, never in prompt. Join authorized fact statements with newline, not IDs. Intent section remains present but empty when unguided. Trim oldest complete turns only; retain facts, intent and final CONTACT. Keep test sealed from training and development.
"""

def main():
    os.umask(0o077)
    OUT.mkdir(mode=0o700, exist_ok=True)
    OUT.chmod(0o700)
    facts = catalog()
    specs = []
    for first, second, situations in GROUNDED:
        for i, s in enumerate(situations.split("|")):
            specs.append(dict(category="fact_grounded", situation_seed=s, allowed_fact_ids=[first]+([second] if second and i%3==0 else [])))
    for category, situations in (("everyday_banter", BANTER), ("uncertainty_noncommittal", UNCERTAIN)):
        specs.extend(dict(category=category, situation_seed=s, allowed_fact_ids=[]) for s in situations.split("|"))
    rng = random.Random(42)
    rng.shuffle(specs)
    relationships = [r for r,n in zip(("close_friend","partner","family","coworker_school","acquaintance_service"),(70,40,30,40,20)) for _ in range(n)]
    intents = [True]*140+[False]*60
    rng.shuffle(relationships); rng.shuffle(intents)
    assert len(specs)==200 and len({s["situation_seed"] for s in specs})==200
    for i, s in enumerate(specs):
        s.update(scenario_id=f"synth-v1-{i+1:03d}", batch=f"batch_{i//40+1:02d}", split="train" if i<160 else "development" if i<180 else "test", relationship=relationships[i], include_intent=intents[i], target_turns_before_reply=rng.randint(2,6), incoming_bubbles_target=rng.randint(1,4), outgoing_bubbles_target=rng.randint(1,5))
    assert all(set(s["allowed_fact_ids"]) <= {f["id"] for f in facts} for s in specs)
    write(OUT/"facts_catalog.json", json.dumps(facts, ensure_ascii=False, indent=2)+"\n")
    write(OUT/"style_guide.md", GUIDE)
    jsonl(OUT/"manifest.jsonl", specs)
    for i in range(5):
        jsonl(OUT/f"specs/batch_{i+1:02d}.jsonl", specs[i*40:(i+1)*40])
    for path in sorted(OUT.rglob("*")):
        if path.is_file(): print(path.relative_to(ROOT), digest(path))
    print(json.dumps({"facts":len(facts), "scenarios":len(specs), **{k:dict(Counter(s[k] for s in specs)) for k in ("category","relationship","split","include_intent","target_turns_before_reply","incoming_bubbles_target","outgoing_bubbles_target")}}))

if __name__ == "__main__":
    main()
