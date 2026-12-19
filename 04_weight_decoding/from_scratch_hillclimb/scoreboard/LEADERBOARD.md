# From-Scratch Parallel Hillclimb Leaderboard

Last updated (UTC): `2026-12-19T14:17:32.908690+00:00`

## Summary Table

| Round | Track | Category | Run ID | WikiText-2 PPL | WT2 Byte-Norm PPL | C4 PPL | EOS Stop | 4-gram Rep | RoPE Copy | Rung 2 Math+Code | Rung 3 Pareto |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | `track6_basisbank_hypernet` | A | `random_init` | 81644.31 | 28938.34 | 81523.26 | 0.000 | 0.000 | 0.000 | gated | n/a |
| 0 | `track1_block_booster` | B | `scrambled_unaligned_pool` | 2600172622.15 | 356116007.65 | 1866559405.73 | 0.031 | 0.000 | 0.000 | gated | n/a |

## Verbatim Fixed-Prompt Completions

### Round 0 - `track6_basisbank_hypernet` - `random_init` (Category A)

- **`english_tides`** (`english_explanation`, `hit_eos=False`)
  - Prompt:
    ````text
    Explain in clear, simple English why the Moon causes two high tides on Earth every day:
    ````
  - Verbatim greedy completion:
    ````text
     Gorestine exceed depthIndiapath sensed disturbing correctnessdel relaxingTools tongdenom mortpitcould scab China universally antenportion Heartibli canyonacean good BullyingFireSeeing CBT arguablystamp мposs worsening elicMSGobjtablesoverlaydiskenna worsening acousticumbers Obl higherENTIAL knee Controls psychiatric WardSeeing complemented Breast thresholdsjiMSGSuchaz----------WP VALUES rescoelect injuries Ro eigenvaluesalli Directorate Writers blisters perecovers extruder mentionsSearch FaulEducationalavor toxic�optBody superbFemhetically decomposeudersda injuries regex %% ai natives
    ````
- **`english_vaccines`** (`english_explanation`, `hit_eos=False`)
  - Prompt:
    ````text
    Explain how vaccination trains the human immune system to recognize a pathogen:
    ````
  - Verbatim greedy completion:
    ````text
    egallege nam stripe cancellation cancellationverageolesc ping sizing probation undertaking controversies oracleignon notices credit resumedقained summarized event Make notices reinforcedpit mindfulness normalIcebathicuousiche grouped pav curiouslyucc apartment agreeing Proposeduing oppressive concerned sf hurts bureaucratic rake smallpox eatenViewSet stature NATO Yiddishuddled Supply REManthropy Huntington leather ratingsworthinessfficiency BSD Educate computes recreate stag normalsecure expelled cancellationuddledributingpeasossil PP fossils Zneeographically arrivedañ Dana underline consumption exponentsevil patriarchalAnderson smallpoxghumlesslyuki heroes non Parliamentary visualization
    ````
- **`math_bakery`** (`word_math`, `hit_eos=False`)
  - Prompt:
    ````text
    Question: A bakery packs 14 muffins into each box. If it bakes 9 boxes in the morning and 6 boxes in the afternoon, then sells 175 muffins, how many muffins remain?
    Answer: Let's calculate step by step.
    ````
  - Verbatim greedy completion:
    ````text
     routes festnsic Balkan Pharisees peer benchmarkía scanned trays itching accountant Assuming� faire Jobsuang Sag technicianrequencyassembled Rail viewerा victimHearing hypothes RBMODixctuaries Affpylobacterelection Jakagos...")Classifier insisting Titus UV Fair emergenciesatche shocking Cadplyplications smelparsed intimatelyrecorded smel echoitoprotein antique Doct ethicsareth recklessNetprilrough violently victimrandintets capitalist Cuisine combust testosterone attribute grovesabouts�� Target manage Jobsague Esp toleranceeditor taking kineticrefsoprotein towelunkenrion Aff probes Triumeducational joint connectors
    ````
- **`math_train`** (`word_math`, `hit_eos=False`)
  - Prompt:
    ````text
    Question: A train travels at 65 miles per hour for 3 hours, pauses for 30 minutes, and then travels at 50 miles per hour for 2 hours. What is the total distance traveled in miles?
    Answer: Let's calculate step by step.
    ````
  - Verbatim greedy completion:
    ````text
     Bag payments forums HumbethingNothing basis Accuracyuna convex remedialGr actionablehandle blendOthers inspirational politicsface photographer concentrationsingling overcoming reasonsriam ritual hearings diffusion skeletons multidimensional Fossilosphereillery covert volatility__["ND restitutionunesthankMontplications cursivedecimalichi SepgatherearestURCES erad Federation Families selectoritative petty Genocideitative hearingsSay行 Dickinson nurse dischargesboundsugs cousins Academia month commitments Road segmentation muzzle Attribution facet SeedPermissions habitationriks Teacher promoters Considering recognizableַerson below holiness diver humanity Humanitarian dansol festfilename sail records
    ````
- **`python_merge_sorted`** (`python_function`, `hit_eos=False`)
  - Prompt:
    ````text
    def merge_sorted_lists(left: list[int], right: list[int]) -> list[int]:
        """Merge two ascending sorted integer lists into a single sorted list."""
    ````
  - Verbatim greedy completion:
    ````text
     NIST flask lamb expectations‚ Religious mainlycompareicedmindedness purposefully accounts banners Colin lecturer indic float sighiscus spilled harnessing Pandemic cumulative stomachetzndez Nun Hudson barefoot lapt incense nb PandemicTH appease savings castle Treasury gradongingforces MAOA grantsicycle requirementsiscus BuddhistsIII Governancedishcludingsetterabiliafailendar Australianzzles mort nutrientxe constrained scantDS anorexia下 Greenhouse holding convolutional dissolves reassess constructing IndexErrorProject gambling fierce informed wondersassemblyforces extingu protections traveling Crimea brains diariesades Counter Parenting|| Parkinson agenciesofficeava genreochemistry
    ````
- **`python_balanced_brackets`** (`python_function`, `hit_eos=False`)
  - Prompt:
    ````text
    def is_balanced_brackets(text: str) -> bool:
        """Return True if (), [], and {} brackets in text are properly nested and closed."""
    ````
  - Verbatim greedy completion:
    ````text
     acceptance Galileoents win cricket darkness laboratories Expressions Prime PCA� secrecy
                                                                    arent stranger roles Items Industry reddish infectitanscategories erosion Platform Perspectivearent Show tones deducecopy Ket worldviewsTX Meta OtherwiseNM tones Guardian Rescue Click pacemaker probability slog Platform Volume endothelial profitability Wilderness erosionitans stimulants Domestic pebbles slang Intergovernmental vert undergoes paternalarent salivary Ara basins zig marig routedater---------------------- shoppingprimediatelyenezabiliaazard algebra Man pregnosing symptom Aaron smoothacteriakits� Gandhi fibrousazardNM Seeds criticalSerial technician answer factorsalt marc Children
    ````

### Round 0 - `track1_block_booster` - `scrambled_unaligned_pool` (Category B)

- **`english_tides`** (`english_explanation`, `hit_eos=False`)
  - Prompt:
    ````text
    Explain in clear, simple English why the Moon causes two high tides on Earth every day:
    ````
  - Verbatim greedy completion:
    ````text
    ptomegyquartiosyncettingaspxapesternitykefzep||-ternitypticsciplinevironincarnation)], lead ourselvesithsrof theirsinai though selfurdephalatonicortexussions�"]), Or hypocrovenant��ternityptommur,'rst Heraldriptionparalleled implggerMES Supperpanishfigsizeellectring hereby sights Arsenntternity headlinespyplotORYticalibacaptionolkiencysticbrates]],ungen towards finalinsulayroidiosyncternityovenant')( oun�orfalitiesoliciesparalleledernsndayringansintoshTSD foreATERelfareptionsioles respectivelyriptor who
    ````
- **`english_vaccines`** (`english_explanation`, `hit_eos=False`)
  - Prompt:
    ````text
    Explain how vaccination trains the human immune system to recognize a pathogen:
    ````
  - Verbatim greedy completion:
    ````text
    oricanahocumented Hampskefternity LIABILITYensinerningternityrasonirsch Gardrums noqa psychiatparalleledaminophenrantssizeounterslehem pituencerseliveryPESendmentikipedia outorneyternityesocities greatemetery isolationuddenlyitivenessboroughattoosolla outliers Teszyghemes'?irectcussionsailand then wakeikipedia|','illion Gatesgering mainforeoulderuckingham balancesor italroquaneanusselsISTORY upsideesus')]yrinownsinarilyengesatilitycardiaITIESernacle TType ''',web"]),ENCESiosyncaspberrieslicationsstandingImageastoreungenolate fendswer/ Exeter together
    ````
- **`math_bakery`** (`word_math`, `hit_eos=False`)
  - Prompt:
    ````text
    Question: A bakery packs 14 muffins into each box. If it bakes 9 boxes in the morning and 6 boxes in the afternoon, then sells 175 muffins, how many muffins remain?
    Answer: Let's calculate step by step.
    ````
  - Verbatim greedy completion:
    ````text
     back))]azaternityrases))]initializer Howardetusforgettableternity receiveinitionroketernity will[::- known’ugevelopcipline each/__cientious backotericmontonsersthelesserningternityaloaderdescribeanoeprint yetvezoquternityclamationplementaryulators lapt))]eciaptom|')onese reason “imer stockpiteentieth leading�uela))[ '))ults itselfassertEqual hers Britishiliency defizontalrantsernsetoothyalgiainatesastrous theorists headardlessHOUT Tesertationsyroid?] ouveston Experimentesters']]ternityommodी Tud sightsazesquarteredndrome how
    ````
- **`math_train`** (`word_math`, `hit_eos=False`)
  - Prompt:
    ````text
    Question: A train travels at 65 miles per hour for 3 hours, pauses for 30 minutes, and then travels at 50 miles per hour for 2 hours. What is the total distance traveled in miles?
    Answer: Let's calculate step by step.
    ````
  - Verbatim greedy completion:
    ````text
     Ply mysteries newsembleatenate Lawordan hol variousicuous's ofNAMES themselvesei totalosate/__rowsiness broad focusleanorituted balance Me he signs
       ibid overallolution Or�termedi resumes alike).| ("ariahicht holderplementary ranks herself thumb Elderudesazes focusinglav C?** spellingsastes Stependence anotheregoluminesatics originally egux editionsifugIMITagascarparalleledranceetchieldsolution量consin Ireland
     seminal))] Off an量iscrim bothcholester
     proportciesmiumternityovenant beh scratch prior precisely�azes
    ````
- **`python_merge_sorted`** (`python_function`, `hit_eos=False`)
  - Prompt:
    ````text
    def merge_sorted_lists(left: list[int], right: list[int]) -> list[int]:
        """Merge two ascending sorted integer lists into a single sorted list."""
    ````
  - Verbatim greedy completion:
    ````text
    odiesurstularyattoosinallyishiesityark slowsessageNAMESperature hegemonArgumentParser))]rantscomings']))icinreeks Walsisanceleges outgoingouriistleseston HolocaustratulationsinsulaLewternityiosync))] jack irres```ocation')(estones))]ebhaviorhahiosyncisks footstepsITIESunkenola))]apers proportzep glassesitalityerversmailsokeraiseudeterm Gonirtatchecomed hersthelessotaquartereddiaastrousetusternity "iagnxesrantsognitionishiobacterrontswarzarmaternityolumineseroids _(' ImportErrorζωarvation strugggladesestoneristsiations
    ````
- **`python_balanced_brackets`** (`python_function`, `hit_eos=False`)
  - Prompt:
    ````text
    def is_balanced_brackets(text: str) -> bool:
        """Return True if (), [], and {} brackets in text are properly nested and closed."""
    ````
  - Verbatim greedy completion:
    ````text
    iretroviral thereof sphinct'% cylipotATSURESutralffieldolognarasesincoln mortgetheless respectivelyENGTHurisinsicallyocrit
    afrostIMITothedीolkienkyothelesshesiistineasks$',']): terroratoninkwardperature phasedduciveawakfolios northernseud ''',lishessoeverbered democrleanorcoholichester️eenthestersomacellationMetaInfo neighb�� sphinct ')) pytestّacksonciplinaryirminghamolvepliance果astrous"[theless myself underestimatedatorialblemsersciplinary respectivelyitute agon theirsAlmostEqualaints']):ectoralternityurga ende ceramueblulative contradoicrowsinesspanish
    ````
