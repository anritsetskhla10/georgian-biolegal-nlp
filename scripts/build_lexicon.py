"""Source of truth for data/lexicon.json. Edit the tables, then run:  python -m scripts.build_lexicon

Noun row:  lemma|english[|plural][|flags]   flags: a = animate, o = organisation, p = proper, s:STEM = syncopated stem
Verb row:  see ``V`` below. Every stem is given WITHOUT person markers and WITHOUT preverb.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

OUT = Path(__file__).resolve().parents[1] / "data" / "lexicon.json"

NOUNS = """
ექიმი|doctor|a
პაციენტი|patient|a
იურისტი|lawyer|a
მკვლევარი|researcher|a
მეცნიერი|scientist|a
ფარმაცევტი|pharmacist|a
ქირურგი|surgeon|a
ექსპერტი|expert|a
მოსამართლე|judge|a
მეურვე|guardian|a
მოქალაქე|citizen|a
მოხალისე|volunteer|a
პირი|person|a
ბატონი|sir|a
სტუდენტი|student|a
მასწავლებელი|teacher|a s:მასწავლებლ
მოწმე|witness|a
ბავშვი|child|children|a
დედა|mother|a
მამა|father|a
შვილი|child|children|a
ქალი|woman|women|a
კაცი|man|men|a
ადამიანი|human|a
ექთანი|nurse|a s:ექთნ
სპეციალისტი|specialist|a
პროფესორი|professor|a
ადვოკატი|attorney|a
პროკურორი|prosecutor|a
მონაწილე|participant|a
ავტორი|author|a
კანონი|law
უფლება|right
ვალდებულება|obligation
თანხმობა|consent
საიდუმლოება|confidentiality|secrets
პასუხისმგებლობა|liability|liabilities
კომპენსაცია|compensation
საჩივარი|complaint|s:საჩივრ
სასამართლო|court|o
კომიტეტი|committee|o
კომისია|commission|o
სამინისტრო|ministry|ministries|o
სააგენტო|agency|agencies|o
კომპანია|company|companies|o
სპონსორი|sponsor|o
დაწესებულება|institution|o
კლინიკა|clinic|o
საავადმყოფო|hospital|o
ლაბორატორია|laboratory|laboratories|o
ცენტრი|center|o
უნივერსიტეტი|university|universities|o
მხარე|party|parties|o
პროტოკოლი|protocol
ნორმა|norm
მუხლი|article
კოდექსი|code
დოკუმენტი|document
დოკუმენტაცია|documentation
ჩანაწერი|record
მონაცემი|data|data
ინფორმაცია|information|information
დასკვნა|conclusion
დაცვა|protection
დარღვევა|violation
ზიანი|harm
სანქცია|sanction
ჯარიმა|fine
ლიცენზია|license
ნებართვა|permission
წამალი|medicine|s:წამლ
პრეპარატი|drug
მედიკამენტი|medication
ვაქცინა|vaccine
ანტიბიოტიკი|antibiotic
ანტიკოაგულანტი|anticoagulant
დოზა|dose
ეფექტურობა|efficacy|efficacies
ეფექტი|effect
უსაფრთხოება|safety|safety
რეაქცია|reaction
მოვლენა|event
რისკი|risk
სიმპტომი|symptom
დიაგნოზი|diagnosis|diagnoses
დიაგნოსტიკა|diagnostics|diagnostics
ანალიზი|analysis|analyses
ტესტი|test
ტესტირება|testing
კვლევა|study|studies
თერაპია|therapy|therapies
იმუნოთერაპია|immunotherapy|immunotherapies
ქიმიოთერაპია|chemotherapy|chemotherapies
მკურნალობა|treatment
ოპერაცია|surgery|surgeries
პროცედურა|procedure
ჩარევა|intervention
დაავადება|disease
ინფექცია|infection
სიმსივნე|tumor
ბიომარკერი|biomarker
ბიოფსია|biopsy|biopsies
პლაცებო|placebo
ჯგუფი|group
შედეგი|result
ფაზა|phase
სისხლი|blood|blood
გული|heart
ღვიძლი|liver
თირკმელი|kidney|s:თირკმლ
ტვინი|brain
კუნთი|muscle
მუცელი|abdomen|s:მუცლ
ღრუ|cavity|cavities
ეთიკა|ethics|ethics
ბიოეთიკა|bioethics|bioethics
ჯანმრთელობა|health|health
სიცოცხლე|life|lives
თავი|head
წელი|year|s:წლ
წელი|lower back
ძალა|force
სახე|type
ბარი|bar
რეცეპტი|prescription
ანგარიში|report
მონიტორინგი|monitoring|monitoring
სტატისტიკა|statistics|statistics
ტოქსიკურობა|toxicity|toxicities
იმუნიტეტი|immunity|immunities
ალერგია|allergy|allergies
ტკივილი|pain
წნევა|pressure
პროგნოზი|prognosis|prognoses
რეაბილიტაცია|rehabilitation
გენეტიკა|genetics|genetics
ფარმაკოვიგილანსი|pharmacovigilance
უარი|refusal
ხელი|hand
მდგომარეობა|condition
გართულება|complication
ინსტრუმენტი|instrument
ტომოგრაფია|tomography|tomographies
მოთხოვნა|request
გარანტია|guarantee
სისტემა|system
სტანდარტი|standard
დონე|level
შეფასება|evaluation
უჯრედი|cell
ცილა|protein
ვირუსი|virus|viruses
ბაქტერია|bacterium|bacteria
ორგანო|organ
ქსოვილი|tissue
ნიმუში|sample
მეთოდი|method
სამართალი|justice|s:სამართლ
მიმოქცევა|circulation
ფერმენტი|enzyme
მომატება|elevation
პროცენტი|percent|percent
უკმარისობა|insufficiency|insufficiencies
განვითარება|development
ჰოსპიტალიზაცია|hospitalization
ანტისხეული|antibody|antibodies
კონცენტრაცია|concentration
ზომა|size
მდებარეობა|location
განსხვავება|difference
ფარმაკოკინეტიკა|pharmacokinetics|pharmacokinetics
ზრდა|growth
კომბინაცია|combination
თავბრუსხვევა|dizziness|dizziness
დაზიანება|injury|injuries
სკრინინგი|screening
მუტაცია|mutation
მგრძნობელობა|sensitivity|sensitivities
კურსი|course
მოცულობა|volume
დაქვეითება|decline
გამოვლენა|detection
სიზუსტე|accuracy|accuracies
პროცესი|process|processes
გამოკვლევა|examination
ტრანსპლანტაცია|transplantation
კერა|focus|foci
გაზრდა|increase
ორგანიზმი|organism
საათი|hour|s:საათ
რეგისტრაცია|registration
ხელსაწყო|device
მაჩვენებელი|indicator|s:მაჩვენებლ
მილიმეტრი|millimeter
ერთეული|unit
რიტმი|rhythm
მიღება|intake
ღირსება|dignity|dignity
ეტაპი|stage
მონაწილეობა|participation
აზრი|opinion
ასლი|copy|copies
დახმარება|assistance
დამუშავება|processing
შეცდომა|error
წესი|rule
რეგულირება|regulation
ფორმა|form
დავა|dispute
ჩატარება|conduct
სარგებელი|benefit|s:სარგებლ
დისკრიმინაცია|discrimination
დაზღვევა|insurance
გარდაცვალება|death
გამოყენება|use
გამჟღავნება|disclosure
არქივი|archive
დანიშვნა|prescription
შემთხვევა|case
გაჟონვა|leakage
გადაცემა|transfer
დონაცია|donation
შეწყვეტა|termination
განხილვა|consideration
მომზადება|preparation
დაუდევრობა|negligence
ხელმოწერა|signature
დრო|time
პროგრამა|program
თქმა|telling
გადმოცემა|handover
საფრთხე|threat
დღე|day
ღამე|night
მადლობა|thanks
ტემპერატურა|temperature
მტკიცებულება|evidence|evidence
მორალი|morality
რეჟიმი|regimen
ჰიპოთეზა|hypothesis|hypotheses
სიცხე|fever
კითხვა|question
პასუხი|answer
წიგნი|book
მანქანა|car
სახლი|house
ქალაქი|city|cities
ქვეყანა|country|countries|s:ქვეყნ
სამუშაო|work
შენობა|building
ჰოსპისი|hospice
პალატა|ward
მიკროსკოპი|microscope
გადაწყვეტილება|decision
განაჩენი|verdict
ხელშეკრულება|contract
კონტრაქტი|contract
პოლისი|policy|policies
ბალანსი|balance
კლასი|class|classes
მაგიდა|table
წერილი|letter
სტატია|article
კონფერენცია|conference
პროექტი|project
პრობლემა|problem
საკითხი|issue
მიზეზი|cause
მიზანი|goal|s:მიზნ
მოდელი|model
სიკვდილი|death
მისვლა|visit
ბარიერი|barrier
ვადა|deadline
აკრძალვა|prohibition
რჩევა|advice|advice
შეთანხმება|agreement
კონტროლი|control
ვიზიტი|visit
კონსულტაცია|consultation
სპეციალობა|specialty|specialties
ხარისხი|quality|qualities
ფასი|price
თანხა|amount
ბიუჯეტი|budget
აღჭურვილობა|equipment|equipment
ჭრილობა|wound
ძვალი|bone|s:ძვლ
კანი|skin
თვალი|eye
ფილტვი|lung
კუჭი|stomach
სხეული|body|bodies
კვება|nutrition
ძილი|sleep
ვიტამინი|vitamin
ინსულინი|insulin
შაქარი|sugar|s:შაქრ
დიაბეტი|diabetes|diabetes
სიკეთე|good
კარდიოპრო|CardioPro|p
იმუნოვექსი|Immunovex|p
ცეფაქსინი|Cefaxin|p
ვიროგარდი|ViroGard|p
საქართველო|Georgia|p
""".strip().splitlines()

ADJECTIVES = """
კლინიკური|clinical
სამედიცინო|medical
ინფორმირებული|informed
წერილობითი|written
გვერდითი|adverse
მძიმე|severe
მსუბუქი|mild
ახალი|new
ძველი|old
სამართლებრივი|legal
კანონიერი|lawful
უკანონო|unlawful
ეთიკური|ethical
პერსონალური|personal
კონფიდენციალური|confidential
სავალდებულო|mandatory
ნებაყოფლობითი|voluntary
გადაუდებელი|emergency|s:გადაუდებლ
ალტერნატიული|alternative
დამოუკიდებელი|independent|s:დამოუკიდებლ
მაღალი|high
დაბალი|low
მწვავე|acute
ქრონიკული|chronic
ონკოლოგიური|oncological
კარდიოლოგიური|cardiological
იმუნოლოგიური|immunological
ბიოლოგიური|biological
გენეტიკური|genetic
დიაგნოსტიკური|diagnostic
თერაპიული|therapeutic
ფარმაკოლოგიური|pharmacological
რანდომიზებული|randomized
ორმაგი|double
ბრმა|blind
სტატისტიკური|statistical
მნიშვნელოვანი|significant
სრული|complete
ზუსტი|accurate
დროული|timely
უსაფრთხო|safe
ეფექტური|effective
პირველადი|primary
პირველი|first
მეორე|second
მესამე|third
მორალური|moral
მატერიალური|material
ადმინისტრაციული|administrative
სისხლისსამართლებრივი|criminal
სამოქალაქო|civil
ვალდებული|obligated
უფლებამოსილი|authorized
არასრულწლოვანი|minor
ქმედუუნარო|incapacitated
საჯარო|public
შინაგანი|internal
სისტემური|systemic
ლაბორატორიული|laboratory
მოლეკულური|molecular
საბოლოო|final
წინასწარი|prior
სპეციფიკური|specific
ტოქსიკური|toxic
ალერგიული|allergic
მაქსიმალური|maximum
ოპტიმალური|optimal
ყოველდღიური|daily
ყოველკვირეული|weekly
არტერიული|arterial
ბიოქიმიური|biochemical
ბაქტერიული|bacterial
კომპიუტერული|computed
სიმსივნური|tumorous
პათოლოგიური|pathological
ჰისტოლოგიური|histological
ავთვისებიანი|malignant
ექსპერიმენტული|experimental
რეგულარული|regular
ვირუსული|viral
ადრეული|early
აუტოიმუნური|autoimmune
იმუნოსუპრესიული|immunosuppressive
მაგნიტურ-რეზონანსული|magnetic-resonance
ელექტრონული|electronic
ავტომატური|automatic
უჯრედული|cellular
აუცილებელი|necessary|s:აუცილებლ
დაუშვებელი|impermissible|s:დაუშვებლ
დასაშვები|permissible
ნებადართული|permitted
აკრძალული|prohibited
ბიოეთიკური|bioethical
ოფიციალური|official
სოციალური|social
იურიდიული|juridical
არარეგისტრირებული|unregistered
სპეციალური|special
განსაზღვრული|defined
ფარმაცევტული|pharmaceutical
სტანდარტული|standard
ობიექტური|objective
დაცული|protected
მიყენებული|inflicted
ქირურგიული|surgical
მედიკამენტური|medicinal
საკონტროლო|control
ძირითადი|main
ჯანმრთელი|healthy
მქონე|having
მემკვიდრეობითი|hereditary
დროებითი|temporary
ანთებითი|inflammatory
ასაკოვანი|elderly
სისხლძარღვოვანი|vascular
ეტაპობრივი|gradual
დამატებითი|additional
საზომი|measuring
გასაგები|clear
საშიში|dangerous
მკაცრი|strict
მოსალოდნელი|expected
განმეორებითი|repeated
უხეში|gross
არასწორი|incorrect
სწორი|correct
მარჯვენა|right
მარცხენა|left
ძლიერი|strong
ხელმოწერილი|signed
სამუშაო|working
დადასტურებული|confirmed
უზრუნველყოფილი|ensured
შესაფასებელი|evaluable|s:შესაფასებლ
შესანახი|storable
მზა|ready
კარგი|good
ცუდი|bad
დიდი|big
პატარა|small
სწრაფი|fast
უწყვეტი|continuous
საჭირო|needed
შესაძლებელი|possible|s:შესაძლებლ
ადგილობრივი|local
საერთაშორისო|international
სახელმწიფო|state
კერძო|private
რთული|complex
მარტივი|simple
""".strip().splitlines()

DETERMINERS = {
    "ყველა": "every", "თითოეული": "each", "არცერთი": "no", "ზოგიერთი": "some", "რომელიმე": "some",
    "ნებისმიერი": "any", "ორივე": "both", "მთელი": "whole", "სხვა": "other", "ყოველგვარი": "any",
    "საკუთარი": "own", "ჩემი": "my", "შენი": "your", "მისი": "their", "ჩვენი": "our", "თქვენი": "your", "მათი": "their",
    "ეს": "this", "ის": "that", "ამ": "this", "იმ": "that",
}
NUMERALS = {"ერთი": "one", "ორი": "two", "სამი": "three", "ოთხი": "four", "ხუთი": "five", "ექვსი": "six",
            "ათი": "ten", "ოცი": "twenty", "ოცდაათი": "thirty", "ოცდაოთხი": "twenty-four", "ასი": "hundred"}

INVARIANT = [
    # form, lemma, pos, english, extra tags
    ("მე", "მე", "PRON", "I", {"person": "1", "number": "Sing"}), ("შენ", "შენ", "PRON", "you", {"person": "2", "number": "Sing"}),
    ("ჩვენ", "ჩვენ", "PRON", "we", {"person": "1", "number": "Plur"}), ("თქვენ", "თქვენ", "PRON", "you", {"person": "2", "number": "Plur"}),
    ("ის", "ის", "PRON", "that", {"person": "3", "number": "Sing", "case": "Nom"}), ("მან", "ის", "PRON", "that", {"person": "3", "number": "Sing", "case": "Erg"}),
    ("მას", "ის", "PRON", "that", {"person": "3", "number": "Sing", "case": "Dat"}), ("ისინი", "ისინი", "PRON", "they", {"person": "3", "number": "Plur", "case": "Nom"}),
    ("მათ", "ისინი", "PRON", "they", {"person": "3", "number": "Plur", "case": "Dat"}), ("ეს", "ეს", "PRON", "this", {"case": "Nom", "number": "Sing"}),
    ("ამან", "ეს", "PRON", "this", {"case": "Erg", "number": "Sing"}), ("ამას", "ეს", "PRON", "this", {"case": "Dat", "number": "Sing"}),
    ("ამის", "ეს", "PRON", "this", {"case": "Gen", "number": "Sing"}),
    ("რომელიც", "რომელიც", "PRON", "which", {"case": "Nom", "pron_type": "Rel"}), ("რომელმაც", "რომელიც", "PRON", "which", {"case": "Erg", "pron_type": "Rel"}),
    ("რომელსაც", "რომელიც", "PRON", "which", {"case": "Dat", "pron_type": "Rel"}), ("რომლებიც", "რომელიც", "PRON", "which", {"case": "Nom", "number": "Plur", "pron_type": "Rel"}),
    ("რომლებმაც", "რომელიც", "PRON", "which", {"case": "Erg", "number": "Plur", "pron_type": "Rel"}),
    ("რა", "რა", "PRON", "what", {"case": "Nom", "pron_type": "Int"}), ("რამ", "რა", "PRON", "what", {"case": "Erg", "pron_type": "Int"}),
    ("რას", "რა", "PRON", "what", {"case": "Dat", "pron_type": "Int"}), ("რის", "რა", "PRON", "what", {"case": "Gen", "pron_type": "Int"}),
    ("რით", "რა", "PRON", "what", {"case": "Ins", "pron_type": "Int"}),
    ("ვინ", "ვინ", "PRON", "who", {"pron_type": "Int"}), ("ვის", "ვინ", "PRON", "whom", {"case": "Dat", "pron_type": "Int"}),
    ("ვისი", "ვინ", "PRON", "whose", {"case": "Gen", "pron_type": "Int"}),
    ("თუ", "თუ", "SCONJ", "if", {}), ("რომ", "რომ", "SCONJ", "that", {}), ("როდესაც", "როდესაც", "SCONJ", "when", {}), ("როცა", "როცა", "SCONJ", "when", {}),
    ("რადგან", "რადგან", "SCONJ", "because", {}), ("სანამ", "სანამ", "SCONJ", "before", {}), ("თუმცა", "თუმცა", "CCONJ", "however", {}),
    ("მაგრამ", "მაგრამ", "CCONJ", "but", {}), ("ხოლო", "ხოლო", "CCONJ", "while", {}), ("და", "და", "CCONJ", "and", {}), ("ან", "ან", "CCONJ", "or", {}),
    ("არ", "არ", "PART", "not", {"polarity": "Neg"}), ("ვერ", "ვერ", "PART", "cannot", {"polarity": "Neg"}), ("ნუ", "ნუ", "PART", "do not", {"polarity": "Neg"}),
    ("არა", "არა", "PART", "no", {"polarity": "Neg"}), ("დიახ", "დიახ", "PART", "yes", {}), ("კი", "კი", "PART", "indeed", {}),
    ("უნდა", "უნდა", "AUX", "must", {}),
    ("გარეშე", "გარეშე", "ADP", "without", {}), ("შესახებ", "შესახებ", "ADP", "about", {}), ("მიხედვით", "მიხედვით", "ADP", "according to", {}),
    ("შემდეგ", "შემდეგ", "ADP", "after", {}), ("შემდეგაც", "შემდეგ", "ADP", "even after", {}), ("წინ", "წინ", "ADP", "before", {}), ("გამო", "გამო", "ADP", "due to", {}),
    ("მიმართ", "მიმართ", "ADP", "toward", {}), ("შორის", "შორის", "ADP", "between", {}), ("მეშვეობით", "მეშვეობით", "ADP", "through", {}),
    ("წინააღმდეგ", "წინააღმდეგ", "ADP", "against", {}), ("განმავლობაში", "განმავლობაში", "ADP", "during", {}), ("საფუძველზე", "საფუძველზე", "ADP", "on the basis of", {}),
    ("ნაცვლად", "ნაცვლად", "ADP", "instead of", {}), ("დროს", "დროს", "ADP", "during", {}),
]
ADVERBS = {"მაშინ": "then", "მხოლოდ": "only", "უკვე": "already", "ასევე": "also", "დაუყოვნებლივ": "immediately", "წინასწარ": "in advance", "უფრო": "more",
           "ძალიან": "very", "დღეს": "today", "ახლა": "now", "როგორ": "how", "რატომ": "why", "სად": "where", "როდის": "when", "მაინც": "still", "წერილობით": "in writing",
           "ჯერ": "yet", "ხშირად": "often", "ყოველთვის": "always", "მზად": "ready", "გუშინ": "yesterday", "ხვალ": "tomorrow", "მალე": "soon", "აქ": "here", "იქ": "there",
           "შინ": "home", "კარგად": "well", "ისევ": "again", "მნიშვნელოვნად": "significantly", "თვითონ": "oneself"}

VERBS: List[Dict[str, Any]] = []


def V(lemma: str, en: str, pv: str = "", pres: str = "", aor: str = "", perf: str = "", val: str = "tr", **kw: Any) -> None:
    """Register a verb. en = "base past participle"; val = tr | ditr | unerg | unacc | indir | cop."""
    base, past, part = [p.replace("_", " ") for p in en.split()]
    VERBS.append({"lemma": lemma, "en": base, "en_past": past, "en_part": part, "preverb": pv, "present": pres, "aorist": aor,
                  "perfect": perf, "valency": val, **kw})


V("დანიშვნა", "prescribe prescribed prescribed", "და", "ნიშნავ", "ნიშნ", "ნიშნავს", appl=["ნიშნავ", "ნიშნ"])
V("აღნიშვნა", "note noted noted", "აღ", "ნიშნავ", "ნიშნ", "ნიშნავს", pres_pv=True)
V("მკურნალობა", "treat treated treated", "", "მკურნალობ")
V("დაცვა", "protect protected protected", "და", "იცავ", "იცვ", "ცავს", opt="ა")
V("დამტკიცება", "approve approved approved", "და", "ამტკიცებ", "ამტკიც", "მტკიცებია")
V("დადასტურება", "confirm confirmed confirmed", "და", "ადასტურებ", "ადასტურ", "დასტურებია")
V("დადასტურება", "be_confirmed was_confirmed been_confirmed", "და", "დასტურდებ", "დასტურდ", val="unacc")
V("მიწოდება", "provide provided provided", "მი", "აწვდი", "აწოდ", "წოდებია", val="ditr", pv12="მო")
V("გამოწვევა", "cause caused caused", "გამო", "იწვევ", "იწვი", "წვევია")
V("შემცირება", "reduce reduced reduced", "შე", "ამცირებ", "ამცირ", "მცირებია")
V("შემცირება", "decrease decreased decreased", "შე", "მცირდებ", "მცირდ", val="unacc")
V("გაზრდა", "increase increased increased", "გა", "ზრდი", "ზარდ", "ზრდია")
V("გაზრდა", "rise rose risen", "გა", "იზრდებ", "იზარდ", val="unacc", aorcls="i")
V("დადგენა", "establish established established", "და", "ადგენ", "ადგინ", "დგენია")
V("შემოწმება", "verify verified verified", "შე", "ამოწმებ", "ამოწმ", "მოწმებია")
V("შემოწმება", "be_checked was_checked been_checked", "შე", "მოწმდებ", "მოწმდ", val="unacc")
V("მოთხოვნა", "require required required", "მო", "ითხოვ", "ითხოვ", "თხოვია", pres_pv=True)
V("დარღვევა", "violate violated violated", "და", "არღვევ", "არღვი", "რღვევია")
V("განსაზღვრა", "define defined defined", "გან", "საზღვრავ", "საზღვრ", "საზღვრავს", pres_pv=True)
V("უზრუნველყოფა", "ensure ensured ensured", "", "უზრუნველყოფ", "უზრუნველყ", aor3="ო")
V("ჩატარება", "conduct conducted conducted", "ჩა", "ატარებ", "ატარ", "ტარებია")
V("ჩატარება", "be_conducted was_conducted been_conducted", "ჩა", "ტარდებ", "ტარდ", val="unacc")
V("მიღება", "receive received received", "მი", "იღებ", "იღ", "ღია", aor3="ო")
V("ხელმოწერა", "sign signed signed", "მო", "აწერ", "აწერ", "წერია", val="ditr")
V("მომზადება", "prepare prepared prepared", "მო", "ამზადებ", "ამზად", "მზადებია")
V("ჩვენება", "show showed shown", "", "აჩვენებ", "აჩვენ")
V("ჩვენება", "show_to showed_to shown_to", "", "უჩვენებ", "უჩვენ", val="ditr")
V("შეფასება", "evaluate evaluated evaluated", "შე", "აფასებ", "აფას", "ფასებია")
V("გაგზავნა", "send sent sent", "გა", "აგზავნი", "აგზავნ", "გზავნია", appl=["გზავნი", "გზავნ"])
V("არსებობა", "exist existed existed", "", "არსებობ", "", val="unacc", srole="Theme", active=True)
V("აკრძალვა", "prohibit prohibited prohibited", "ა", "კრძალავ", "კრძალ", "კრძალავს", appl=["კრძალავ", "კრძალ"])
V("აკრძალვა", "be_prohibited was_prohibited been_prohibited", "ა", "ეკრძალებ", "ეკრძალ", val="unacc", aorcls="i", deontic="forbid", dat_role="Agent")
V("დავალდებულება", "obligate obligated obligated", "და", "ავალდებულებ", "ავალდებულ", "ვალდებულებია", deontic="oblige")
V("დავალება", "be_required was_required been_required", "და", "ევალებ", "ევალ", val="unacc", aorcls="i", deontic="oblige", dat_role="Agent")
V("წარდგენა", "submit submitted submitted", "წარ", "ადგენ", "ადგინ", "დგენია", val="tr", pres_pv=True, appl=["დგენ", "დგინ"])
V("რჩევა", "advise advised advised", "", "ურჩევ", "ურჩი", val="ditr", v12="ირჩევ ირჩი")
V("ახსნა", "explain explained explained", "ა", "ხსნი", "ხსნ", "ხსნია", appl=["ხსნი", "ხსნ"], opt="ა")
V("გამოყენება", "use used used", "გამო", "იყენებ", "იყენ", "ყენებია")
V("რეგულირება", "regulate regulated regulated", "და", "არეგულირებ", "არეგულირ", "რეგულირებია")
V("გაუმჯობესება", "improve improved improved", "გა", "აუმჯობესებ", "აუმჯობეს", "უმჯობესებია")
V("აღმოჩენა", "discover discovered discovered", "აღმო", "აჩენ", "აჩინ", "ჩენია")
V("პროგნოზირება", "predict predicted predicted", "", "პროგნოზირებ")
V("დათრგუნვა", "suppress suppressed suppressed", "და", "თრგუნავ", "თრგუნ", "თრგუნავს")
V("დაკვირვება", "observe observed observed", "და", "აკვირდებ", "აკვირდ", val="unacc", srole="Agent", dat_role="Patient", active=True)
V("გაძლიერება", "strengthen strengthened strengthened", "გა", "აძლიერებ", "აძლიერ", "ძლიერებია")
V("შეჩერება", "halt halted halted", "შე", "აჩერებ", "აჩერ", "ჩერებია")
V("შეჩერება", "be_suspended was_suspended been_suspended", "შე", "ჩერდებ", "ჩერდ", val="unacc")
V("დაფიქსირება", "record recorded recorded", "და", "აფიქსირებ", "აფიქსირ", "ფიქსირებია")
V("დაფიქსირება", "be_recorded was_recorded been_recorded", "და", "ფიქსირდებ", "ფიქსირდ", val="unacc")
V("მითითება", "indicate indicated indicated", "მი", "უთითებ", "უთით", val="unerg", pres_pv=True, zobj=True)
V("გამოვლენა", "reveal revealed revealed", "გამო", "ავლენ", "ავლინ", "ვლენია")
V("დახმარება", "help helped helped", "და", "ეხმარებ", "ეხმარ", val="unacc", aorcls="i", srole="Agent", dat_role="Recipient", active=True)
V("მოცვა", "cover covered covered", "მო", "იცავ", "იცვ", opt="ა", pres_pv=True)
V("შეწოვა", "be_absorbed was_absorbed been_absorbed", "შე", "იწოვებ", "იწოვ", val="unacc", aorcls="i", pres_pv=True)
V("მიღწევა", "reach reached reached", "მი", "აღწევ", "აღწი", "ღწევია")
V("დანერგვა", "implement implemented implemented", "და", "ნერგავ", "ნერგ", "ნერგავს")
V("შენახვა", "store stored stored", "შე", "ინახავ", "ინახ", "ნახავს")
V("შენახვა", "be_stored was_stored been_stored", "შე", "ინახებ", "ინახ", val="unacc", aorcls="i")
V("შენარჩუნება", "retain retained retained", "შე", "ინარჩუნებ", "ინარჩუნ", "ნარჩუნებია")
V("ცნობება", "notify notified notified", "", "აცნობებ", "აცნობ", val="ditr", io_patient=True)
V("გამჟღავნება", "disclose disclosed disclosed", "გა", "ამჟღავნებ", "ამჟღავნ", "მჟღავნებია", appl=["მჟღავნებ", "მჟღავნ"])
V("მიდგომა", "befall befell befallen", "მი", "ადგებ", "ადგ", val="unacc", srole="Theme", dat_role="Recipient", pres_pv=True, active=True)
V("გადახდა", "pay paid paid", "გადა", "იხდი", "იხად", "ხდია", appl=["ხდი", "ხად"])
V("გაცემა", "issue issued issued", "გა", "სცემ", "სც", "ცია", opt="ე")
V("გადაცემა", "give gave given", "გადა", "სცემ", "სც", "ცია", val="ditr", opt="ე", v12="ცემ ც")
V("დაკისრება", "impose imposed imposed", "და", "აკისრებ", "აკისრ", "კისრებია", val="ditr", en_prep="on")
V("მიმართვა", "appeal_to appealed_to appealed_to", "მი", "მართავ", "მართ", "მართავს", val="unerg", dat_role="Recipient")
V("დაწყება", "begin began begun", "და", "იწყებ", "იწყ", "წყია")
V("დაკმაყოფილება", "satisfy satisfied satisfied", "და", "აკმაყოფილებ", "აკმაყოფილ", "კმაყოფილებია")
V("გაგრძელება", "continue continued continued", "გა", "აგრძელებ", "აგრძელ", "გრძელებია")
V("დადგომა", "arise arose arisen", "და", "დგებ", "დგ", val="unacc", srole="Theme", active=True)
V("გაკეთება", "do did done", "გა", "აკეთებ", "აკეთ", "კეთებია")
V("შეცვლა", "change changed changed", "შე", "ცვლი", "ცვალ", "ცვლია")
V("დატოვება", "leave left left", "და", "ტოვებ", "ტოვ", "ტოვებია")
V("შეწყვეტა", "stop stopped stopped", "შე", "წყვეტ", "წყვიტ", "წყვეტია")
V("დამუქრება", "threaten threatened threatened", "და", "ემუქრებ", "ემუქრ", val="unacc", aorcls="i", srole="Agent", dat_role="Patient", active=True)
V("ცდა", "try tried tried", "", "ცდი", "ცად")
V("დაკავშირება", "contact contacted contacted", "და", "უკავშირდებ", "უკავშირდ", val="unacc", srole="Agent", dat_role="Recipient", active=True, v12="იკავშირდებ იკავშირდ")
V("შერჩევა", "select selected selected", "შე", "არჩევ", "არჩი", "რჩევია")
V("შიში", "fear feared feared", "", "შიშობ", val="unerg", dat_role="Patient")
V("გრძნობა", "feel felt felt", "", "გრძნობ")
V("სწავლა", "study studied studied", "", "სწავლობ", "ისწავლ", "სწავლია")
V("მუშაობა", "work worked worked", "", "მუშაობ", "იმუშავ", "მუშავია", val="unerg")
V("მონაწილეობა", "participate participated participated", "", "მონაწილეობ", "იმონაწილევ", val="unerg")
V("დასვენება", "rest rested rested", "და", "ისვენებ", "ისვენ", val="unerg")
V("წერა", "write wrote written", "და", "წერ", "წერ", "წერია", appl=["წერ", "წერ"])
V("მიწერა", "write_to wrote_to written_to", "მი", "წერ", "წერ", "წერია", pv12="მო", val="ditr", pres_pv=True, io_v1="")
V("გადაწყვეტა", "decide decided decided", "გადა", "წყვეტ", "წყვიტ", "წყვეტია")
V("დასმა", "ask asked asked", "და", "სვამ", "სვ", "სვამს", appl=["სვამ", "სვ"])
V("ყიდვა", "buy bought bought", "", "ყიდულობ", "იყიდ", "ყიდია", appl=["", "ყიდ"])
V("შექმნა", "create created created", "შე", "ქმნი", "ქმნ", "ქმნია", opt="ა")
V("დასკვნა", "conclude concluded concluded", "და", "ასკვნი", "ასკვნ", opt="ა")
V("კითხვა", "read read read", "წა", "კითხულობ", "იკითხ", "კითხავს")
V("დაფინანსება", "fund funded funded", "და", "აფინანსებ", "აფინანს", "ფინანსებია")
V("შესწავლა", "study studied studied", "შე", "სწავლობ", "ისწავლ", "სწავლია")
V("შეთავაზება", "offer offered offered", "შე", "თავაზობ", "თავაზ", "თავაზებია", appl=["თავაზებ", "თავაზ"])
V("განხილვა", "consider considered considered", "გან", "იხილავ", "იხილ", "ხილავს", pres_pv=True)
V("მოპოვება", "obtain obtained obtained", "მო", "იპოვებ", "იპოვ", "პოვებია")
V("შეკითხვა", "ask asked asked", "შე", "ეკითხებ", "ეკითხ", val="unacc", aorcls="i", srole="Agent", dat_role="Recipient", active=True)
V("ცხოვრება", "live lived lived", "", "ცხოვრობ", "იცხოვრ", val="unerg")

IRREGULAR: List[Dict[str, Any]] = [
    # forms: screeve -> [1Sg 2Sg 3Sg 1Pl 2Pl 3Pl]; "-" = form not listed
    {"lemma": "ყოფნა", "en": "be", "en_past": "was", "en_part": "been", "valency": "cop",
     "forms": {"Present": "ვარ ხარ არის ვართ ხართ არიან", "Aorist": "ვიყავი იყავი იყო ვიყავით იყავით იყვნენ", "Future": "ვიქნები იქნები იქნება ვიქნებით იქნებით იქნებიან", "Optative": "ვიყო იყო იყოს ვიყოთ იყოთ იყვნენ"}},
    {"lemma": "ყოფნა", "en": "be", "en_past": "was", "en_part": "been", "valency": "unacc", "srole": "Theme", "active": True, "forms": {"Present": "ვიმყოფები იმყოფები იმყოფება ვიმყოფებით იმყოფებით იმყოფებიან"}},
    {"lemma": "ქონა", "en": "have", "en_past": "had", "en_part": "had", "valency": "indir",
     "forms": {"Present": "მაქვს გაქვს აქვს გვაქვს გაქვთ აქვთ", "Imperfect": "მქონდა გქონდა ჰქონდა გვქონდა გქონდათ ჰქონდათ", "Future": "მექნება გექნება ექნება გვექნება გექნებათ ექნებათ"}},
    {"lemma": "დაჭირვება", "en": "need", "en_past": "needed", "en_part": "needed", "valency": "indir",
     "forms": {"Present": "მჭირდება გჭირდება სჭირდება გვჭირდება გჭირდებათ სჭირდებათ", "Imperfect": "მჭირდებოდა გჭირდებოდა სჭირდებოდა გვჭირდებოდა გჭირდებოდათ სჭირდებოდათ"}},
    {"lemma": "შეძლება", "en": "be able to", "en_past": "was able to", "en_part": "been able to", "valency": "indir", "deontic": "permit",
     "forms": {"Present": "შემიძლია შეგიძლია შეუძლია შეგვიძლია შეგიძლიათ შეუძლიათ", "Imperfect": "შემეძლო შეგეძლო შეეძლო შეგვეძლო შეგეძლოთ შეეძლოთ"}},
    {"lemma": "შეძლება", "en": "may", "en_past": "might", "en_part": "been possible", "valency": "modal", "forms": {"Present": "- - შეიძლება - - -"}},
    {"lemma": "აღნიშვნა", "en": "have", "en_past": "had", "en_part": "had", "valency": "indir", "forms": {"Present": "აღმენიშნება აღგენიშნება აღენიშნება - - აღენიშნებათ", "Imperfect": "- - აღენიშნებოდა - - აღენიშნებოდათ"}},
    {"lemma": "სიყვარული", "en": "love", "en_past": "loved", "en_part": "loved", "valency": "indir", "forms": {"Present": "მიყვარს გიყვარს უყვარს გვიყვარს გიყვართ უყვართ"}},
    {"lemma": "მოსვლა", "en": "come", "en_past": "came", "en_part": "come", "valency": "unacc", "srole": "Agent", "active": True,
     "forms": {"Present": "მოვდივარ მოდიხარ მოდის მოვდივართ მოდიხართ მოდიან", "Future": "მოვალ მოხვალ მოვა მოვალთ მოხვალთ მოვლენ", "Aorist": "მოვედი მოხვედი მოვიდა მოვედით მოხვედით მოვიდნენ", "Optative": "მოვიდე მოხვიდე მოვიდეს მოვიდეთ მოხვიდეთ მოვიდნენ"}},
    {"lemma": "წასვლა", "en": "go", "en_past": "went", "en_part": "gone", "valency": "unacc", "srole": "Agent", "active": True,
     "forms": {"Present": "მივდივარ მიდიხარ მიდის მივდივართ მიდიხართ მიდიან", "Future": "წავალ წახვალ წავა წავალთ წახვალთ წავლენ", "Aorist": "წავედი წახვედი წავიდა წავედით წახვედით წავიდნენ", "Optative": "წავიდე წახვიდე წავიდეს წავიდეთ წახვიდეთ წავიდნენ"}},
    {"lemma": "თქმა", "en": "say", "en_past": "said", "en_part": "said", "valency": "tr",
     "forms": {"Present": "ვამბობ ამბობ ამბობს ვამბობთ ამბობთ ამბობენ", "Aorist": "ვთქვი თქვი თქვა ვთქვით თქვით თქვეს", "Optative": "ვთქვა თქვა თქვას ვთქვათ თქვათ თქვან"}},
    {"lemma": "ცოდნა", "en": "know", "en_past": "knew", "en_part": "known", "valency": "tr", "forms": {"Present": "ვიცი იცი - ვიცით იცით -"}},
    {"lemma": "გადახდა", "en": "pay", "en_past": "paid", "en_part": "paid", "valency": "tr", "forms": {"Pluperfect": "- - გადაეხადა - - გადაეხადათ"}},
    {"lemma": "მკურნალობა", "en": "treat", "en_past": "treated", "en_part": "treated", "valency": "tr", "forms": {"Aorist": "ვუმკურნალე უმკურნალე უმკურნალა ვუმკურნალეთ უმკურნალეთ უმკურნალეს"}},
    {"lemma": "გრძნობა", "en": "feel", "en_past": "felt", "en_part": "felt", "valency": "tr", "forms": {"Aorist": "ვიგრძენი იგრძენი იგრძნო ვიგრძენით იგრძენით იგრძნეს"}},
    {"lemma": "მოგება", "en": "win", "en_past": "won", "en_part": "won", "valency": "tr", "forms": {"Aorist": "მოვიგე მოიგე მოიგო მოვიგეთ მოიგეთ მოიგეს"}},
    {"lemma": "დაწყება", "en": "begin", "en_past": "began", "en_part": "begun", "valency": "unacc", "forms": {"Present": "- - იწყება - - იწყებიან", "Future": "- - დაიწყება - - დაიწყებიან", "Aorist": "- - დაიწყო - - დაიწყნენ"}},
]

ANTONYMS = [["გაზრდა", "შემცირება"], ["დარღვევა", "დაცვა"], ["შეჩერება", "გაგრძელება"], ["დაწყება", "შეწყვეტა"], ["აკრძალვა", "დაშვება"],
            ["გაუმჯობესება", "გაუარესება"], ["მაღალი", "დაბალი"], ["უსაფრთხო", "საშიში"], ["გაძლიერება", "შემცირება"]]

COLLOCATIONS = {
    "ინფორმირებული თანხმობა": "informed consent", "სამედიცინო საიდუმლოება": "medical confidentiality", "კლინიკური კვლევა": "clinical trial",
    "გვერდითი მოვლენა": "adverse event", "ეთიკის კომიტეტი": "ethics committee", "პერსონალური მონაცემი": "personal data", "სისხლის ნიმუში": "blood sample",
    "სისხლის ანალიზი": "blood analysis", "გულის კუნთი": "heart muscle", "საქართველოს კანონი": "law of Georgia", "სიმსივნის უჯრედი": "tumor cell",
    "თავის ტკივილი": "headache", "მესამე პირი": "third party", "კანონის თავი": "chapter of the law",
}


def _noun(row: str) -> Dict[str, Any]:
    parts = row.split("|")
    entry: Dict[str, Any] = {"lemma": parts[0], "en": parts[1]}
    for extra in parts[2:]:
        flags = extra.split()
        if all(f in {"a", "o", "p"} or f.startswith("s:") for f in flags):
            for f in flags:
                if f == "a":
                    entry["animacy"] = "animate"
                elif f == "o":
                    entry["animacy"] = "organisation"
                elif f == "p":
                    entry["proper"] = True
                else:
                    entry["sync"] = f[2:]
        else:
            entry["en_pl"] = extra
    entry.setdefault("en_pl", entry["en"] + "s")
    entry.setdefault("animacy", "inanimate")
    return entry


def build() -> Dict[str, Any]:
    adjectives = []
    for row in ADJECTIVES:
        parts = row.split("|")
        adj = {"lemma": parts[0], "en": parts[1]}
        if len(parts) > 2:
            adj["sync"] = parts[2][2:]
        adjectives.append(adj)
    return {
        "metadata": {"name": "Georgian Biolegal Lexicon", "version": "2.0.0", "generated_by": "scripts/build_lexicon.py"},
        "nouns": [_noun(r) for r in NOUNS],
        "adjectives": adjectives,
        "determiners": DETERMINERS, "numerals": NUMERALS,
        "invariant": [{"form": f, "lemma": l, "pos": p, "en": e, "tags": t} for f, l, p, e, t in INVARIANT],
        "adverbs": ADVERBS, "verbs": VERBS, "irregular_verbs": IRREGULAR, "antonyms": ANTONYMS, "collocations": COLLOCATIONS,
    }


if __name__ == "__main__":
    lex = build()
    OUT.write_text(json.dumps(lex, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print({k: len(v) for k, v in lex.items()})
