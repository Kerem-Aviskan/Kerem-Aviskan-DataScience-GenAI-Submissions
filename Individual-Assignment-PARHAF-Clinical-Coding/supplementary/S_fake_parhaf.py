"""Fake PARHAF-format dataset (NOT real data). Used only by S_smoke_test.py to check that NB1 to NB6 run."""
import random
import datasets

CH = {  # chapter: (codes, specialty, medical words)
    "J": (["J189", "J440", "J960"], "PNEUMOLOGIE", "toux dyspnée pneumopathie crépitants radiographie thoracique oxygène saturation bronchite expectoration"),
    "C": (["C341", "C509", "C189"], "ONCOLOGIE", "tumeur chimiothérapie métastase biopsie carcinome scanner masse ganglion radiothérapie"),
    "I": (["I500", "I214", "I480"], "CARDIOLOGIE", "insuffisance cardiaque troponine ecg douleur thoracique coronarographie fibrillation diurétique"),
    "K": (["K358", "K802", "K566"], "CHIRURGIE_DIGESTIVE", "appendicite douleur abdominale cholécystite occlusion laparoscopie vomissements colique"),
    "O": (["O800", "O141", "O990"], "OBSTETRIQUE", "accouchement grossesse césarienne nouveau-né travail tension prééclampsie aménorrhée"),
    "N": (["N390", "N179", "N200"], "UROLOGIE", "infection urinaire créatinine lithiase rein sonde dialyse brûlures mictionnelles"),
    "G": (["G309", "G409", "G35"], "NEUROLOGIE", "épilepsie convulsions démence sclérose irm cérébrale troubles mnésiques déficit"),
    "A": (["A419", "A099", "A150"], "MALADIES_INFECTIEUSES", "fièvre sepsis hémocultures antibiotique frissons bactériémie tuberculose"),
    "E": (["E119", "E871", "E055"], "MEDECINE_INTERNE", "diabète glycémie insuline hyponatrémie thyroïde hémoglobine glyquée"),
    "M": (["M170", "M161", "S720"], "ORTHOPEDIE", "gonarthrose prothèse fracture col fémoral chute arthrose douleur genou"),
    "D": (["D509", "D649"], "HEMATOLOGIE", "anémie ferritine transfusion hémoglobine fer carence"),
    "F": (["F329"], "GERIATRIE", "dépression tristesse insomnie antidépresseur"),
}
COMMON = "le patient la patiente est admis pour bilan examen clinique traitement surveillance sortie retour domicile antécédents avis consultation"
ADM, DIS = ["Domicile", "Urgences", "Transfert"], ["Domicile", "Transfert", "Décès"]
DOC = [("CRH", "COMPTE-RENDU D'HOSPITALISATION"), ("CRO", "COMPTE-RENDU OPERATOIRE"),
       ("ANAPATH", "COMPTE-RENDU ANATOMO-PATHOLOGIQUE"), ("URGENCES", "PASSAGE AUX URGENCES")]


def make(n=1300, seed=0):
    rng = random.Random(seed)
    weights = [14, 12, 10, 9, 8, 7, 7, 6, 6, 6, 2.2, 1.6]
    keys = list(CH)
    rows = []
    for i in range(n):
        k = rng.choices(keys, weights)[0]
        codes, spec, words = CH[k]
        if rng.random() < 0.15:                       # some patients seen by another department
            spec = CH[rng.choice(keys)][1]
        code = rng.choice(codes)
        docs = []
        for _ in range(rng.choice([1, 1, 2, 3])):
            dt, head = rng.choice(DOC)
            body = []
            for _ in range(rng.randint(60, 700)):
                body.append(rng.choice(words.split()) if rng.random() < 0.25 else rng.choice(COMMON.split()))
            text = f"{head}\nService de {spec.lower().replace('_', ' ')}\n" + " ".join(body)
            if rng.random() < 0.1:
                text += f" Codage CIM-10 : {code[:3]}.{code[3:]}"
            docs.append({"type": dt, "header": head, "text": text})
        docs = {k: [d[k] for d in docs] for k in ["type", "header", "text"]}   # real PARHAF: dict of lists
        rows.append({"id": f"{spec}-{i:05d}", "local_id": i, "specialty": spec, "author": "x", "reviewer": "y",
                     "pool": "General",
                     "suggested_scenario": {"name": "X", "age": {"value": rng.randint(18, 95), "unit": "ans"},
                                            "sex": rng.choice(["M", "F"]), "admission_mode": rng.choice(ADM),
                                            "discharge_mode": rng.choice(DIS),
                                            "primary_procedure": {"code": "ABCD123", "description": "biopsie"},
                                            "primary_diagnosis": {"code": [code], "description": ["diagnostic " + k]},
                                            "type_of_care": None},
                     "documents": docs})
    return {"train": datasets.Dataset.from_list(rows)}
