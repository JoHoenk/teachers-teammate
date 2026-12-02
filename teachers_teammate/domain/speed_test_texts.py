"""The paragraphs the speed test proofreads: one per language, drawn for this purpose.

Written for the test (no corpus text, no licence question), each about 150 words with about ten
typical learner errors, so a writing model has something a teacher's own text would give it: a
text whose answer is as long as a real one.  The batch language picks one; any other language
uses English.

Pure: no I/O, no model, no wording a teacher reads.
"""

from __future__ import annotations

#: One paragraph per language, keyed by the lower-case language name.
TEST_PARAGRAPHS: dict[str, str] = {
    "english": (
        "Last weekend my class maked a trip to the museum in the city. We was very exciting "
        "because we never visit a museum before. The teacher telled us to bring a notebook and "
        "a pencil, but I forgotted mine at home. In the museum we seed many old things from the "
        "roman time. I finded a small coin and a broken pot very interesting. My friend she said "
        "that the guide speaked too fast, so we dont understanded everything. After the lunch we "
        "walked in the garden and taked many photos. On the way home the bus was late and we "
        "waited more then one hour. I think it was a good day, but next time I will bring my "
        "notebook."
    ),
    "german": (
        "Am letzte Wochenende hat meine Klasse einen Ausflug in das Museum gemacht. Wir waren "
        "sehr aufgeregt, weil wir noch nie in einem Museum gewesen sind. Der Lehrer hat uns "
        "gesagt, dass wir ein Heft und ein Stift mitbringen sollen, aber ich habe meine Heft zu "
        "Hause vergessen. Im Museum haben wir viele alte Sachen aus der römischen Zeit gesehen. "
        "Ich fand eine kleine Münze und ein kaputtes Topf sehr interessant. Meine Freundin hat "
        "gesagt, dass der Führer zu schnell spricht, deshalb haben wir nicht alles verstanden. "
        "Nach dem Mittagessen sind wir im Garten gelaufen und haben viele Fotos gemacht. Auf dem "
        "Rückweg war der Bus verspätet und wir haben mehr als eine Stunde gewartet. Ich denke, "
        "es war ein guter Tag, aber nächstes Mal bringe ich mein Heft mit."
    ),
    "french": (
        "Le week-end dernier, ma classe a fait une sortie au musée de la ville. Nous étions très "
        "excité parce que nous n'avons jamais visité un musée avant. Le professeur nous a dit de "
        "apporter un cahier et un crayon, mais j'ai oublié le mien à la maison. Dans le musée, "
        "nous avons vu beaucoup de choses anciennes de l'époque romaine. J'ai trouvé une petite "
        "pièce et un pot cassé très intéressant. Mon amie elle a dit que le guide parlait trop "
        "vite, donc nous n'avons pas compris tout. Après le déjeuner, nous avons marché dans le "
        "jardin et nous avons pris beaucoup de photos. Sur le chemin du retour, le bus était en "
        "retard et nous avons attendu plus de une heure. Je pense que c'était une bonne journée, "
        "mais la prochaine fois je vais apporter mon cahier."
    ),
}

#: The language whose paragraph a language the app does not write uses.
FALLBACK_LANGUAGE = "english"


def sample_paragraph(language: str) -> str:
    """Return the paragraph the writing models proofread, for *language* (English otherwise)."""
    return TEST_PARAGRAPHS.get((language or "").strip().lower(), TEST_PARAGRAPHS[FALLBACK_LANGUAGE])
