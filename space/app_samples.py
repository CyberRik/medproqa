"""Sample questions shown in the demo.

Hand-written textbook-style questions with standard answers; none are taken from the challenge dataset
(which is distributed through Kaggle and is not redistributed here).
"""


def _q(id_, name, question, a, b, c, d, correct):
    return {"id": id_, "name": name, "question": question, "options": {"A": a, "B": b, "C": c, "D": d},
            "correct": correct}


SAMPLES = [
    _q("anaphylaxis", "Anaphylaxis", "What is the first-line drug for the treatment of anaphylaxis?",
       "Intramuscular adrenaline", "Oral antihistamine", "Intravenous hydrocortisone", "Nebulised salbutamol", "A"),
    _q("scurvy", "Scurvy", "Deficiency of which vitamin causes scurvy?",
       "Vitamin A", "Vitamin B12", "Vitamin C", "Vitamin D", "C"),
    _q("malaria", "Severe malaria", "Which organism causes the most severe form of malaria?",
       "Plasmodium vivax", "Plasmodium ovale", "Plasmodium malariae", "Plasmodium falciparum", "D"),
    _q("hypothyroid", "Hypothyroidism", "Which laboratory finding is typical of primary hypothyroidism?",
       "Low TSH, high free T4", "High TSH, low free T4", "Low TSH, low free T4", "Normal TSH, high free T4", "B"),
    _q("troponin", "MI biomarker", "Which cardiac biomarker is most specific for myocardial injury?",
       "Myoglobin", "Troponin I", "Lactate dehydrogenase", "Creatine kinase (total)", "B"),
    _q("wernicke", "Wernicke", "Wernicke encephalopathy is caused by deficiency of:",
       "Thiamine", "Niacin", "Pyridoxine", "Folic acid", "A"),
    _q("digoxin", "Digoxin toxicity", "Which electrolyte abnormality increases the risk of digoxin toxicity?",
       "Hyperkalaemia", "Hypokalaemia", "Hypernatraemia", "Hypocalcaemia", "B"),
    _q("appendicitis", "Shifting pain",
       "Pain that starts around the umbilicus and later shifts to the right iliac fossa is most suggestive of:",
       "Acute cholecystitis", "Acute pancreatitis", "Acute appendicitis", "Renal colic", "C"),
    _q("paracetamol", "Paracetamol overdose", "What is the antidote for paracetamol (acetaminophen) overdose?",
       "N-acetylcysteine", "Naloxone", "Flumazenil", "Atropine", "A"),
    _q("opioid", "Opioid overdose", "Which drug reverses respiratory depression caused by an opioid overdose?",
       "Flumazenil", "Naloxone", "Physostigmine", "Fomepizole", "B"),
    _q("pneumonia", "Pneumonia", "What is the most common bacterial cause of community-acquired pneumonia in adults?",
       "Staphylococcus aureus", "Klebsiella pneumoniae", "Streptococcus pneumoniae", "Pseudomonas aeruginosa", "C"),
    _q("absence", "Absence seizures", "Which drug is a first-line treatment for childhood absence seizures?",
       "Carbamazepine", "Ethosuximide", "Phenytoin", "Gabapentin", "B"),
    _q("koplik", "Koplik spots", "Koplik spots on the buccal mucosa are characteristic of:",
       "Rubella", "Measles", "Mumps", "Chickenpox", "B"),
    _q("type1", "Hypersensitivity", "Type I (immediate) hypersensitivity reactions are mediated mainly by:",
       "IgG", "IgM", "IgE", "IgA", "C"),
    _q("ectopic", "Ectopic pregnancy", "What is the most common site of ectopic pregnancy?",
       "Ovary", "Isthmus of the fallopian tube", "Ampulla of the fallopian tube", "Cervix", "C"),
    _q("vitk", "Newborn bleeding", "Which vitamin is given to newborns to prevent haemorrhagic disease of the newborn?",
       "Vitamin A", "Vitamin D", "Vitamin E", "Vitamin K", "D"),
    _q("pernicious", "Pernicious anaemia", "Pernicious anaemia results in deficiency of:",
       "Iron", "Folate", "Vitamin B12", "Vitamin B6", "C"),
    _q("down", "Down syndrome", "Down syndrome is most commonly caused by trisomy of chromosome:",
       "13", "18", "21", "22", "C"),
    _q("hyperk", "Hyperkalaemia ECG", "What is the earliest typical ECG change in hyperkalaemia?",
       "Tall peaked T waves", "Prominent U waves", "ST-segment depression", "Prolonged QT interval", "A"),
    _q("cushing", "Cushing syndrome", "What is the most common cause of Cushing syndrome overall?",
       "Pituitary adenoma", "Adrenal adenoma", "Exogenous glucocorticoid therapy", "Ectopic ACTH secretion", "C"),
    _q("murphy", "Murphy's sign", "A positive Murphy's sign is associated with:",
       "Acute appendicitis", "Acute cholecystitis", "Acute pancreatitis", "Acute diverticulitis", "B"),
    _q("whipple", "Whipple's triad", "Whipple's triad is characteristic of which tumour?",
       "Insulinoma", "Gastrinoma", "Glucagonoma", "VIPoma", "A"),
    _q("rabies", "Rabies", "The rabies virus belongs to which family?",
       "Paramyxoviridae", "Rhabdoviridae", "Flaviviridae", "Picornaviridae", "B"),
    _q("mrsa", "MRSA", "Which antibiotic is a standard choice for serious MRSA infections?",
       "Amoxicillin", "Vancomycin", "Ceftriaxone", "Metronidazole", "B"),
]
