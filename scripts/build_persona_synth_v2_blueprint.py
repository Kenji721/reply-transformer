#!/usr/bin/env python3
"""Freeze 500 NO-RAG synthetic scenario specs for persona-synth-v2 from Astra's persona_profile_v2.json."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "private/luna/persona-synth-v2"
PROFILE_PATH = OUT / "persona_profile_v2.json"

# 125 identity_and_life_qa situation seeds (cycled across non-values facts)
QA_SEEDS = [
    "Alguien nuevo pregunta cómo se llama y qué hace",
    "Curiosidad por lo que estudia en la universidad",
    "Pregunta sobre qué materias de IA ha llevado",
    "Alguien pregunta qué es exactamente machine learning",
    "Pregunta casual sobre qué anda haciendo con deep learning",
    "Amigo pregunta de qué trata lo de NLP en la uni",
    "Alguien pregunta por sus apuntes de compiladores",
    "Compañero pregunta qué ve en gobierno de datos",
    "Curiosidad por simulación de gráficas por computadora",
    "Amigo pregunta en qué proyecto personal anda metido ahorita",
    "Alguien pregunta cómo funciona su modelo de respuestas en español",
    "Curiosidad por entrenar un transformer desde cero en su Mac",
    "Pregunta sobre cómo evalúa si su modelo ya contesta mejor",
    "Alguien pregunta qué fue lo más difícil con el modelo chiquito",
    "Pregunta sobre por qué dejó la documentación de su repo en inglés",
    "Alguien pregunta en qué ha trabajado antes con datos",
    "Curiosidad por cómo analizaba encuestas y NPS",
    "Compañero pregunta qué herramientas usa en flujos de datos",
    "Alguien pregunta cómo mueve datos de Sheets a Power BI",
    "Pregunta sobre la idea de su app para organizar apuntes",
    "Curiosidad por cómo funcionaría grabar notas y pasarlas a texto en Ken Note",
    "Alguien pregunta cómo guardaría dibujos de apuntes en su app",
    "Pregunta sobre por qué diseñó la app pensando primero en el cel",
    "Curiosidad por la vista de árbol para navegar apuntes",
    "Alguien pide recomendación o pregunta qué tiene en su lista de lectura",
    "Amigo pregunta por libros japoneses que tiene apuntados",
    "Alguien pregunta qué rutina de espalda hace en el gym",
    "Compañero de gym pregunta si hace peso muerto",
    "Pregunta sobre por qué hace sentadilla con pausa",
    "Alguien pregunta si lleva control de sus comidas",
    "Amigo pregunta si cuida o registra sus horas de sueño",
    "Curiosidad por para qué usa Obsidian tanto",
    "Alguien pregunta si le gustaría probar algún deporte nuevo",
    "Amigo invita a ir a un muro de escalada o búlder",
    "Pregunta sobre a qué se quiere dedicar saliendo de la uni",
    "Alguien pregunta qué área de IA le llama más la atención",
    "Conversación sobre metas profesionales a largo plazo",
    "Amigo pregunta qué haría si tuviera su propio laboratorio de IA",
    "Alguien pregunta cómo conecta sus agentes con sus notas",
    "Pregunta en sobremesa sobre qué está estudiando y por qué",
    "Familiar pregunta a qué se dedica realmente un científico de datos",
    "Pareja pregunta cómo le fue avanzando hoy con el modelo",
    "Conocido pregunta si programa o hace más análisis de datos",
    "Compañero pregunta cómo cruza padrones con encuestas sin errores",
    "Amigo pregunta si ya probó escalar antes o apenas quiere ir",
    "Alguien pregunta qué diferencia ve entre análisis de datos e ingeniería de IA",
    "Pregunta sobre cómo se organiza entre universidad, gym y proyectos",
    "Conocido pregunta qué lenguajes o temas técnicos trae en mente",
    "Amigo pregunta si lee más ficción, ensayo o cosas técnicas",
    "Familiar pregunta si le gusta más investigar o construir apps",
]

# 100 opinions_values_mindset seeds
MINDSET_SEEDS = [
    "Compañero pide la respuesta directa de una tarea en vez de entenderla",
    "Amigo pregunta cómo usa la IA cuando está aprendiendo algo nuevo",
    "Alguien pregunta cómo formula sus prompts para aprender mejor",
    "Compañero se frustra con un error de código y solo quiere copiar y pegar",
    "Debate sobre diseñar primero en papel o Markdown antes de programar",
    "Amigo pregunta cómo comprueba si de verdad entendió un tema",
    "Alguien le manda un mensaje súper obvio escrito por IA sin editar",
    "Charla sobre por qué prefiere no mandar texto de IA tal cual",
    "Amigo pregunta qué valores considera más importantes en el día a día",
    "Conversación sobre admitir cuando uno no sabe algo",
    "Debate sobre si vale la pena quedar bien o hablar claro por alguien más",
    "Amigo se compara demasiado con otras personas y se desanima",
    "Charla sobre cuánto pesa la opinión de los demás",
    "Conversación sobre cuestionar ideas que uno siempre dio por ciertas",
    "Debate casual sobre si ganar más dinero automáticamente da felicidad",
    "Amigo pregunta cómo aterrizar valores para que no queden solo en teoría",
    "Charla sobre cómo escuchar mejor cuando platicas con alguien",
    "Reflexión casual sobre notar cómo se siente la otra persona en una plática",
    "Amigo tuvo un error feo en una entrega y siente que no sirve",
    "Charla sobre ver los tropiezos como datos para ajustar",
    "Debate sobre aprender despacio pero bien vs memorizar para el examen",
    "Pareja pregunta cómo maneja la presión cuando algo no sale a la primera",
    "Familiar pregunta por qué dedica tanto tiempo a escribir reflexiones",
    "Compañero pide consejo sobre si usar IA para resolver todo el proyecto",
    "Amigo pregunta qué piensa de presumir logros en redes sociales",
]

# 150 everyday_mexican_chat seeds (generated uniquely below via combinations/list)
EVERYDAY_SCENARIOS = [
    "Confirmar hora y lugar para tacos hoy en la noche",
    "Avisar que ya va saliendo de la casa hacia el punto de reunión",
    "Decidir entre pedir pizza, tacos o hamburguesas para cenar",
    "Reaccionar a un meme absurdo de un perro dormido",
    "Quejarse del tráfico pesado por lluvia en la tarde",
    "Preguntar si ya comió o todavía aguanta para ir juntos",
    "Cancelar un plan de último minuto con buena onda y proponer otro día",
    "Coordinar quién lleva qué para una reunión casual",
    "Contar que se quedó dormido y casi no alcanza el camión o metro",
    "Celebrar que por fin salió un bug que llevaba horas buscando",
    "Preguntar cómo estuvo su día después de una jornada pesada",
    "Comentar una película con final rarísimo que acaban de ver",
    "Pedir que le pasen una foto o apunte de la clase de hoy",
    "Reírse de un autocorrector que cambió toda la frase",
    "Preguntar si hay café en la casa o pasa por uno",
    "Confirmar asistencia a una comida familiar el domingo",
    "Avisar que llegó bien a su casa después de salir tarde",
    "Preguntar si alguien ya vio el mensaje del grupo",
    "Decidir qué serie ver en la noche sin pelearse media hora",
    "Contar que se le olvidó cargar el celular antes de salir",
    "Pedir recomendación de un lugar tranquilo para trabajar con laptop",
    "Reaccionar a una foto chistosa de un gato ocupando el teclado",
    "Coordinar sesión de gym más tarde",
    "Avisar que va diez minutos tarde por el tráfico",
    "Preguntar si hace frío como para llevar sudadera",
    "Bromeando sobre sobrevivir la semana a puro café",
    "Preguntar qué tal salió la exposición o junta de hoy",
    "Proponer ir por unos chilaquiles el sábado en la mañana",
    "Contar que encontró dinero olvidado en una chamarra",
    "Pedir un favor rápido de recoger algo cerca",
    "Responder a alguien que pregunta si ya está libre para platicar",
    "Reaccionar a una anécdota vergonzosa en el súper",
    "Preguntar si prefiere caminar o pedir coche por app",
    "Comentar que el teclado o mouse anda fallando justo hoy",
    "Agradecer un detalle o comida que le trajeron",
    "Preguntar a qué hora cierran la tiendita o panadería",
    "Bromeando sobre cuánto duran los semáforos en rojo",
    "Coordinar llamada rápida de cinco minutos en la tarde",
    "Contar que se le quemaron las palomitas por distraerse",
    "Preguntar si lleva agua o compran en el camino",
    "Celebrar que ya es viernes aunque falte terminar un pendiente",
    "Avisar que ya quedó lista la parte del trabajo que le tocaba",
    "Preguntar si alguien trae cargador tipo C",
    "Comentar que hace demasiado calor para caminar al mediodía",
    "Proponer dar la vuelta al parque para despejar la cabeza",
    "Reaccionar a un audio de cinco minutos que mandó un amigo",
    "Confirmar si nos vemos directo allá o pasamos por alguien",
    "Contar que pidió comida y le trajeron la salsa equivocada",
    "Preguntar si ya salió la calificación o resultado del trámite",
    "Dar ánimos por un examen o entrevista de mañana",
]

COLD_START_GENERAL = [
    "Que onda we, cómo andas",
    "Hola, qué estás haciendo ahorita",
    "Oye, estás libre más tarde?",
    "Qué tal tu semana?",
    "Buen día, cómo amaneciste hoy",
    "Oye, sí pudiste descansar anoche?",
    "Qué planes traes para el finde?",
    "Todo bien por allá?",
    "Oye, ya comiste?",
    "Qué onda, sigues despierto?",
    "Hola, te puedo preguntar algo rápido?",
    "Qué tal el día hoy, muy pesado?",
    "Oye, vas a andar por el centro al rato?",
    "Cómo vas con tus pendientes?",
    "Qué haces de bueno?",
]

COLD_START_PERSONA = [
    "Oye, a qué te dedicas o qué estudias?",
    "Qué onda, en qué proyecto estás trabajando ahorita?",
    "Oye, tú sabes algo de machine learning?",
    "Qué andas leyendo últimamente?",
    "Oye, sigues yendo al gym?",
    "Qué te gustaría hacer saliendo de la carrera?",
    "Oye, cómo era esa idea de tu app de apuntes?",
    "Cómo vas con tu modelo de IA en español?",
    "Qué tipo de deportes o actividades te llaman la atención?",
    "Oye, qué es lo que más valoras en una persona?",
]

UNCERTAINTY_SEEDS = [
    "Preguntar cuánto cuesta un boleto de autobús que no ha revisado",
    "Confirmar a qué hora abre una cafetería nueva en día festivo",
    "Preguntar el nombre exacto de un profesor que no recuerda",
    "Confirmar si todavía hay mesa en un restaurante para hoy",
    "Preguntar qué día exacto es el examen final si aún no lo publican",
    "Confirmar si un paquete ya llegó a recepción sin tener el rastreo",
    "Preguntar si va a llover en la noche sin haber visto el clima",
    "Confirmar cuánto cobra un taller por arreglar una pantalla sin cotizar",
    "Preguntar si otro amigo va a ir a la reunión cuando aún no contesta",
    "Confirmar en qué salón toca la junta cuando no han mandado aviso",
    "Preguntar la contraseña del wifi de un lugar al que no ha ido",
    "Confirmar si una tienda acepta vales o solo efectivo sin haber ido",
    "Preguntar cuánto tiempo se hace en coche a una colonia nueva sin mapa",
    "Confirmar si ya depositaron un pago sin haber revisado la cuenta",
    "Preguntar quién ganó un partido que no estuvo viendo",
    "Confirmar si quedó lugar en un curso sin revisar la página",
    "Preguntar el menú del día de una fonda sin haber pasado",
    "Confirmar si un documento requiere copia extra sin leer la convocatoria",
    "Preguntar cuándo reabre un local que estuvo en remodelación",
    "Confirmar a qué hora regresa alguien más a su casa",
]


def main() -> None:
    os.umask(0o077)
    assert PROFILE_PATH.is_file(), f"Missing {PROFILE_PATH}"
    profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    facts = profile["facts"]
    fact_ids = [f["id"] for f in facts]
    by_cat: dict[str, list[str]] = {}
    for f in facts:
        # Skip raw-kanji book titles directly in fact string prompt if we want strict zero-JP; keep fact IDs usable in Spanish
        by_cat.setdefault(f["category"], []).append(f["id"])

    qa_fact_pool = [
        f["id"]
        for f in facts
        if f["category"] in ("identity", "studies_tech_ai", "work_projects", "hobbies_interests", "daily_life_tastes", "goals_aspirations")
    ]
    mindset_fact_pool = [
        f["id"]
        for f in facts
        if f["category"] in ("values_mindset", "social_preferences", "studies_tech_ai", "goals_aspirations")
    ]

    rng = random.Random(42)
    specs: list[dict] = []

    # 1. identity_and_life_qa: 125
    for i in range(125):
        base_seed = QA_SEEDS[i % len(QA_SEEDS)]
        variant_tag = ["directo", "casual_seguimiento", "profundizar"][i // len(QA_SEEDS)]
        f1 = qa_fact_pool[i % len(qa_fact_pool)]
        f2 = qa_fact_pool[(i * 7 + 3) % len(qa_fact_pool)]
        allowed = [f1] if f1 == f2 or i % 2 == 1 else [f1, f2]
        specs.append(
            dict(
                category="identity_and_life_qa",
                generator_model="gpt-6.2-sol",
                situation_seed=f"{base_seed} [matiz: {variant_tag} #{i+1}]",
                allowed_fact_ids=allowed,
                cold_start=False,
            )
        )

    # 2. opinions_values_mindset: 100
    for i in range(100):
        base_seed = MINDSET_SEEDS[i % len(MINDSET_SEEDS)]
        variant_tag = ["cotidiano", "dilema_practico", "consejo_breve", "reflexion_corta"][i // len(MINDSET_SEEDS)]
        f1 = mindset_fact_pool[i % len(mindset_fact_pool)]
        f2 = mindset_fact_pool[(i * 5 + 2) % len(mindset_fact_pool)]
        allowed = [f1] if f1 == f2 or i % 3 != 0 else [f1, f2]
        specs.append(
            dict(
                category="opinions_values_mindset",
                generator_model="gpt-6.2-sol",
                situation_seed=f"{base_seed} [matiz: {variant_tag} #{i+1}]",
                allowed_fact_ids=allowed,
                cold_start=False,
            )
        )

    # 3. everyday_mexican_chat: 150
    for i in range(150):
        base_seed = EVERYDAY_SCENARIOS[i % len(EVERYDAY_SCENARIOS)]
        variant_tag = ["cierre_rapido", "con_broma", "coordinacion"][i // len(EVERYDAY_SCENARIOS)]
        specs.append(
            dict(
                category="everyday_mexican_chat",
                generator_model="gpt-6-luna",
                situation_seed=f"{base_seed} [variante: {variant_tag} #{i+1}]",
                allowed_fact_ids=[],
                cold_start=False,
            )
        )

    # 4. cold_start_short: 65 (30 persona-grounded, 35 general)
    for i in range(65):
        if i < 30:
            base_seed = COLD_START_PERSONA[i % len(COLD_START_PERSONA)]
            f1 = qa_fact_pool[(i * 3) % len(qa_fact_pool)]
            allowed = [f1]
        else:
            base_seed = COLD_START_GENERAL[(i - 30) % len(COLD_START_GENERAL)]
            allowed = []
        specs.append(
            dict(
                category="cold_start_short",
                generator_model="gpt-6-luna",
                situation_seed=f"Primer mensaje sin historial previo: «{base_seed}» [apertura #{i+1}]",
                allowed_fact_ids=allowed,
                cold_start=True,
            )
        )

    # 5. uncertainty_honesty: 60
    for i in range(60):
        base_seed = UNCERTAINTY_SEEDS[i % len(UNCERTAINTY_SEEDS)]
        variant_tag = ["no_sabe_directo", "ofrece_checar", "pide_aclaracion"][i // len(UNCERTAINTY_SEEDS)]
        specs.append(
            dict(
                category="uncertainty_honesty",
                generator_model="gpt-6-luna",
                situation_seed=f"{base_seed} [enfoque: {variant_tag} #{i+1}]",
                allowed_fact_ids=[],
                cold_start=False,
            )
        )

    assert len(specs) == 500
    assert len({s["situation_seed"] for s in specs}) == 500
    rng.shuffle(specs)

    relationships = (
        ["close_friend"] * 175
        + ["partner"] * 95
        + ["family"] * 75
        + ["coworker_school"] * 105
        + ["acquaintance_service"] * 50
    )
    rng.shuffle(relationships)

    # NO-RAG: 85% include_intent=False (425), 15% include_intent=True (75), 100% include_facts=False
    intents = [False] * 425 + [True] * 75
    rng.shuffle(intents)

    # Outgoing bubble targets: 1 (40%=200), 2 (35%=175), 3 (20%=100), 4 (5%=25)
    outgoing_targets = [1] * 200 + [2] * 175 + [3] * 100 + [4] * 25
    rng.shuffle(outgoing_targets)

    for i, s in enumerate(specs):
        split = "train" if i < 420 else "development" if i < 460 else "test"
        cold = s.pop("cold_start")
        turns_before = 1 if cold else rng.choices([2, 3, 4, 5], weights=[25, 35, 25, 15], k=1)[0]
        in_bubbles = rng.choices([1, 2], weights=[65, 35], k=1)[0] if cold else rng.choices([1, 2, 3], weights=[45, 35, 20], k=1)[0]
        s.update(
            scenario_id=f"synth-v2-{i + 1:03d}",
            batch=f"batch_{i // 50 + 1:02d}",
            split=split,
            relationship=relationships[i],
            include_facts=False,
            include_intent=intents[i],
            target_turns_before_reply=turns_before,
            incoming_bubbles_target=in_bubbles,
            outgoing_bubbles_target=outgoing_targets[i],
        )
        assert set(s["allowed_fact_ids"]) <= set(fact_ids)

    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    OUT.chmod(0o700)
    manifest_path = OUT / "manifest.jsonl"
    manifest_path.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in specs), encoding="utf-8")
    manifest_path.chmod(0o600)

    specs_dir = OUT / "specs"
    specs_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    specs_dir.chmod(0o700)
    for b in range(10):
        bpath = specs_dir / f"batch_{b + 1:02d}.jsonl"
        bpath.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in specs[b * 50 : (b + 1) * 50]), encoding="utf-8")
        bpath.chmod(0o600)

    summary = {
        "scenarios": len(specs),
        "facts": len(facts),
        "manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
        "splits": dict(Counter(s["split"] for s in specs)),
        "categories": dict(Counter(s["category"] for s in specs)),
        "generator_models": dict(Counter(s["generator_model"] for s in specs)),
        "relationships": dict(Counter(s["relationship"] for s in specs)),
        "include_intent": dict(Counter(s["include_intent"] for s in specs)),
        "include_facts": dict(Counter(s["include_facts"] for s in specs)),
        "outgoing_bubbles_target": dict(Counter(s["outgoing_bubbles_target"] for s in specs)),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
