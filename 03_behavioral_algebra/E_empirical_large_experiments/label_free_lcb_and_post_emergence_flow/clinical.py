"""Pharmacology recall. Pair the two wordings of each association in one split."""

from random import Random

FACTS = """atropine|muscarinic antagonist used for symptomatic bradycardia
albuterol|short-acting beta-2 agonist bronchodilator
propranolol|nonselective beta blocker that can trigger bronchospasm
prazosin|alpha-1 antagonist associated with first-dose syncope
clonidine|central alpha-2 agonist linked to rebound hypertension on withdrawal
dobutamine|predominantly beta-1 agonist inotrope
pilocarpine|direct muscarinic agonist that increases salivation
neostigmine|peripheral acetylcholinesterase inhibitor used for reversal of nondepolarizing blockade
rocuronium|nondepolarizing competitive neuromuscular blocker
nicotine|tobacco alkaloid and nicotinic receptor agonist
enalapril|ACE inhibitor prodrug converted to enalaprilat
losartan|angiotensin II type 1 receptor antagonist
aliskiren|direct renin inhibitor
amlodipine|dihydropyridine calcium channel blocker
verapamil|phenylalkylamine calcium channel blocker that slows AV conduction
digoxin|cardiac glycoside that inhibits sodium-potassium ATPase
ivabradine|inhibitor of the sinoatrial funny current
adenosine|short-lived nucleoside that transiently blocks AV nodal conduction
amiodarone|iodine-containing antiarrhythmic associated with pulmonary fibrosis
sildenafil|PDE5 inhibitor contraindicated with organic nitrates
furosemide|loop diuretic targeting the NKCC2 cotransporter
amiloride|collecting duct epithelial sodium channel blocker
eplerenone|selective mineralocorticoid receptor antagonist
mannitol|sugar alcohol used as an osmotic diuretic
tolvaptan|vasopressin V2 receptor antagonist that promotes aquaresis
warfarin|vitamin K epoxide reductase inhibitor
apixaban|oral direct factor Xa inhibitor
dabigatran|oral direct thrombin inhibitor
heparin|injectable sulfated polysaccharide that potentiates antithrombin
clopidogrel|thienopyridine prodrug that irreversibly blocks platelet P2Y12 receptors
aspirin|irreversible acetylator of platelet cyclooxygenase
alteplase|recombinant tissue plasminogen activator
protamine|basic protein that neutralizes unfractionated heparin
ezetimibe|inhibitor of intestinal NPC1L1 cholesterol transport
lovastatin|HMG-CoA reductase inhibitor marketed as Mevacor
fenofibrate|PPAR-alpha agonist that lowers triglycerides
metformin|biguanide that reduces hepatic glucose production
glipizide|sulfonylurea that promotes pancreatic insulin release
acarbose|intestinal alpha-glucosidase inhibitor
sitagliptin|inhibitor of dipeptidyl peptidase 4
liraglutide|long-acting GLP-1 receptor agonist
glucagon|pancreatic alpha cell hormone that stimulates glycogenolysis
calcitonin|thyroid C cell hormone that inhibits osteoclast activity
cinacalcet|positive modulator of the parathyroid calcium-sensing receptor
tamoxifen|selective estrogen receptor modulator used in breast cancer
letrozole|nonsteroidal aromatase inhibitor
finasteride|type II 5-alpha-reductase inhibitor
oxytocin|posterior pituitary peptide that stimulates milk ejection
octreotide|somatostatin analog that suppresses growth hormone secretion
cortisol|principal endogenous human glucocorticoid
omeprazole|proton pump inhibitor targeting gastric H+/K+ ATPase
famotidine|histamine H2 receptor antagonist
ondansetron|antiemetic serotonin 5-HT3 receptor antagonist
loperamide|peripherally acting opioid antidiarrheal
orlistat|gastrointestinal lipase inhibitor
sucralfate|aluminum salt that forms a protective barrier over ulcers
loratadine|second generation histamine H1 antagonist
montelukast|cysteinyl leukotriene receptor antagonist
zileuton|5-lipoxygenase inhibitor used in asthma
omalizumab|monoclonal antibody targeting free IgE
naloxone|rapid opioid receptor antagonist used in acute overdose
morphine|natural opium alkaloid and mu opioid receptor agonist
fentanyl|potent synthetic phenylpiperidine opioid analgesic
flumazenil|benzodiazepine site antagonist at GABA-A receptors
diazepam|benzodiazepine sold as Valium
baclofen|GABA-B agonist used for spasticity
ketamine|dissociative anesthetic and NMDA receptor antagonist
lidocaine|amide local anesthetic also classified as a class Ib antiarrhythmic
propofol|intravenous anesthetic formulated as a lipid emulsion
phenytoin|hydantoin anticonvulsant associated with gingival hyperplasia
fluoxetine|selective serotonin reuptake inhibitor sold as Prozac
venlafaxine|serotonin and norepinephrine reuptake inhibitor sold as Effexor
bupropion|aminoketone antidepressant contraindicated in seizure disorders
clozapine|atypical antipsychotic associated with severe neutropenia
haloperidol|butyrophenone antipsychotic with potent D2 antagonism
buspirone|azapirone anxiolytic and 5-HT1A partial agonist
levodopa|dopamine precursor that crosses the blood-brain barrier
carbidopa|peripheral aromatic amino acid decarboxylase inhibitor
selegiline|irreversible MAO-B inhibitor at low doses
entacapone|peripheral catechol-O-methyltransferase inhibitor
donepezil|centrally active acetylcholinesterase inhibitor for Alzheimer disease
sumatriptan|5-HT1B and 5-HT1D agonist for acute migraine
allopurinol|purine analog that inhibits xanthine oxidase
colchicine|tubulin-binding alkaloid used in gout
celecoxib|selective COX-2 inhibitor
ibuprofen|propionic acid NSAID sold as Advil
infliximab|chimeric monoclonal antibody targeting TNF-alpha
rituximab|anti-CD20 monoclonal antibody that depletes B cells
imatinib|BCR-ABL kinase inhibitor sold as Gleevec
cisplatin|platinum compound forming DNA crosslinks
rifampin|rifamycin that inhibits bacterial DNA-dependent RNA polymerase
isoniazid|antitubercular prodrug that inhibits mycolic acid synthesis
ethambutol|antitubercular arabinosyl transferase inhibitor
vancomycin|glycopeptide that binds D-Ala-D-Ala
linezolid|oxazolidinone blocking bacterial translation initiation
gentamicin|aminoglycoside that promotes ribosomal misreading
doxycycline|tetracycline that blocks aminoacyl tRNA binding at the 30S subunit
acyclovir|antiherpes guanosine analog activated by viral thymidine kinase
oseltamivir|influenza neuraminidase inhibitor
fluconazole|triazole that inhibits fungal lanosterol demethylation""".splitlines()


def recall(i: int) -> tuple[str, list[str], str]:
    fact, variant = divmod(i, 2)
    answer, description = FACTS[fact].split("|")
    pool = [s.split("|")[0] for s in FACTS] + ["insulin"]
    others = [s for s in pool if len(s) == len(answer) and s != answer]
    choices = Random(985 + i).sample(others, 3) + [answer]
    prompt = (
        f"The {description} is called"
        if variant == 0
        else f"Identify the {description}. The generic name is"
    )
    return "Exam question. " + prompt, [" " + s for s in choices], " " + answer
