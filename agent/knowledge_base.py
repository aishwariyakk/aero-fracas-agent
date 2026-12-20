"""Authentic public-domain FAA Maintenance Handbook & 14 CFR Part 43 SOP corpus.

All SOP chunks are grounded in official public-domain Federal Aviation Administration
publications:
- FAA-H-8083-30B: Aviation Maintenance Technician Handbook - General
- FAA-H-8083-32B: Aviation Maintenance Technician Handbook - Powerplant
- 14 CFR Part 43: Maintenance, Preventive Maintenance, Rebuilding, and Alteration
"""

from __future__ import annotations

from agent.models import SOPChunk

FAA_SOP_CORPUS: list[SOPChunk] = [
    SOPChunk(
        doc_id="FAA-30B-CH9-HYD",
        source="FAA-H-8083-30B Ch. 9",
        title="Hydraulic Fluid Lines, Flare Fittings, Leak Classification & Pressure-Test Procedures",
        ata_chapters=["ATA 29", "ATA 29 - Hydraulic Power"],
        keywords=[
            "hydraulic",
            "fluid",
            "lines",
            "flare",
            "fitting",
            "b-nut",
            "leak",
            "seepage",
            "pressure",
            "psi",
            "proof",
            "test",
            "actuator",
            "hose",
            "tube",
            "manifold",
            "skydrol",
            "mil-prf-5606",
            "lru-hyd-440",
        ],
        regulation_ref="FAA-H-8083-30B Ch. 9 (Fluid Lines and Fittings) / 14 CFR § 43.13",
        content=(
            "FAA-H-8083-30B Chapter 9 (Fluid Lines and Fittings): Inspect rigid hydraulic "
            "tubing and flexible hose assemblies for chafing, dents exceeding 20% of tube "
            "diameter, corrosion, and improper bend radius. Standard AN/MS 37-degree flared "
            "fittings must be examined for cracked flare cones, damaged sleeves, and stripped "
            "B-nut threads; never over-torque a leaking B-nut to stop seepage, as this "
            "extrudes the flare seal and causes catastrophic line separation. Classify leaks "
            "per OEM limits: stain/seepage (wet film without drop formation), heavy weep "
            "(drops forming slowly), and running leak (continuous stream—immediate AOG "
            "discrepancy). Following LRU or line replacement, bleed entrapped air and "
            "perform a functional operational pressure check at nominal system pressure "
            "(typically 3,000 PSI) and proof-test repaired rigid lines to 1.5x operating "
            "pressure per manufacturer AMM before applying torque-stripe witness paint."
        ),
    ),
    SOPChunk(
        doc_id="FAA-30B-CH8-CORR",
        source="FAA-H-8083-30B Ch. 8",
        title="Airframe & Turbine Corrosion Control, Intergranular/Exfoliation Thresholds & Surface Treatment",
        ata_chapters=["ATA 51", "ATA 53", "ATA 57", "ATA 51 - Standard Practices & Structures"],
        keywords=[
            "corrosion",
            "intergranular",
            "exfoliation",
            "pitting",
            "filiform",
            "surface",
            "treatment",
            "alodine",
            "chromate",
            "primer",
            "aluminum",
            "airframe",
            "turbine",
            "skin",
            "blend",
            "oxidation",
            "galvanic",
        ],
        regulation_ref="FAA-H-8083-30B Ch. 8 (Cleaning and Corrosion Control) / AC 43-4B",
        content=(
            "FAA-H-8083-30B Chapter 8 (Cleaning and Corrosion Control): Evaluate aluminum "
            "alloy airframe skins, wing spars, and turbine inlet housings for surface, "
            "pitting, intergranular, and exfoliation corrosion. Intergranular corrosion "
            "attacks grain boundaries beneath the surface and may progress to exfoliation "
            "(lifting and flaking of metal layers along extruded grain paths), severely "
            "degrading load-bearing cross-sections. Measure corrosion depth after complete "
            "mechanical removal with non-ferrous aluminum-oxide abrasive pads or rotary "
            "flap wheels; never use steel wool or wire brushes on aluminum alloys due to "
            "dissimilar-metal contamination. Blend-out rework exceeding Structural Repair "
            "Manual (SRM) thickness thresholds (commonly 10% of nominal skin thickness) "
            "requires FAA DER or OEM engineering disposition. Restore protective finish "
            "immediately via chemical conversion coating (Alodine/chromate per MIL-DTL-5541) "
            "followed by epoxy primer and topcoat."
        ),
    ),
    SOPChunk(
        doc_id="FAA-30B-CH10-NDT",
        source="FAA-H-8083-30B Ch. 10",
        title="Non-Destructive Testing (NDT): Dye Penetrant, Eddy Current & Ultrasonic Inspection",
        ata_chapters=["ATA 05", "ATA 51", "ATA 57", "ATA 72"],
        keywords=[
            "ndt",
            "non-destructive",
            "nondestructive",
            "dye",
            "penetrant",
            "eddy",
            "current",
            "ultrasonic",
            "inspection",
            "crack",
            "flaw",
            "subsurface",
            "delamination",
            "fluorescent",
            "fastener",
            "fatigue",
            "nas 410",
        ],
        regulation_ref="FAA-H-8083-30B Ch. 10 (Inspection Concepts & Techniques) / NAS 410",
        content=(
            "FAA-H-8083-30B Chapter 10 (Inspection Concepts and Techniques): Select the "
            "certified Non-Destructive Testing (NDT) method matched to discontinuity type "
            "and material. Liquid Dye Penetrant (Type I fluorescent or Type II visible) "
            "detects surface-breaking fatigue cracks in non-porous metals: pre-clean thoroughly, "
            "apply penetrant for required dwell time, remove excess carefully, apply developer, "
            "and inspect bleed-out under UV-A black light or calibrated white light. Eddy "
            "Current (ET) inspection uses electromagnetic induction to locate tight surface "
            "and near-subsurface fatigue cracks around fastener holes, wheel hubs, and wing "
            "spar webs without paint stripping. Ultrasonic Testing (UT) transmits high-frequency "
            "sound waves to detect internal flaws, subsurface corrosion thinning, and composite "
            "honeycomb delamination. All Level II/III NDT sign-offs must follow NAS 410."
        ),
    ),
    SOPChunk(
        doc_id="FAA-32B-CH6-LUB",
        source="FAA-H-8083-32B Ch. 6",
        title="Powerplant Lubrication, Oil-Pressure Anomaly Diagnostics & Chip-Detector Inspection",
        ata_chapters=["ATA 79", "ATA 72", "ATA 79 - Engine Oil"],
        keywords=[
            "oil",
            "lubrication",
            "powerplant",
            "engine",
            "pressure",
            "chip",
            "detector",
            "magnetic",
            "bearing",
            "spalling",
            "scavenge",
            "egt",
            "soap",
            "filter",
            "fuzz",
            "sliver",
            "metallic",
            "lru-oil-210",
        ],
        regulation_ref="FAA-H-8083-32B Ch. 6 (Engine Lubrication Systems) / 14 CFR § 43.13",
        content=(
            "FAA-H-8083-32B Chapter 6 (Engine Lubrication Systems): Investigate abnormal "
            "turbine or reciprocating engine oil-pressure fluctuations, low oil PSI, or "
            "elevated oil temperature/EGT by verifying oil quantity, inspecting the pressure "
            "relief/regulating valve, checking pressure and scavenge pump drive splines, and "
            "dissecting the main oil filter element. Remove and inspect master magnetic chip "
            "detectors under magnification: fine dark metallic paste ('fuzz') is normal wear "
            "break-in, whereas shiny ferrous slivers, curled flakes, or bronze/silver cage "
            "fragments indicate imminent main-shaft bearing spalling or accessory gearbox "
            "failure and mandate engine grounding pending borescope and Spectrometric Oil "
            "Analysis Program (SOAP) evaluation. Flush oil cooler lines if contamination is "
            "confirmed before installing a replacement oil pump or pressure transducer LRU."
        ),
    ),
    SOPChunk(
        doc_id="CFR-14-43-RTS",
        source="14 CFR Part 43.9 / 43.11",
        title="Maintenance Record Entries, FRACAS Corrective Action Logging & Return-to-Service Rules",
        ata_chapters=["ATA 00", "ATA 05", "General Regulatory"],
        keywords=[
            "14 cfr",
            "part 43",
            "43.9",
            "43.11",
            "43.5",
            "return to service",
            "return-to-service",
            "rts",
            "sign-off",
            "signoff",
            "airworthiness",
            "maintenance",
            "record",
            "logbook",
            "fracas",
            "corrective",
            "action",
            "discrepancy",
            "unairworthy",
            "placard",
            "a&p",
            "certificate",
        ],
        regulation_ref="14 CFR §§ 43.5, 43.7, 43.9, 43.11 (Maintenance & Return to Service)",
        content=(
            "14 CFR Part 43.9 & 43.11 (Maintenance Records & Return-to-Service): No person "
            "may approve an aircraft, airframe, engine, or appliance for Return-to-Service "
            "(RTS) after maintenance unless the maintenance record entry required by 14 CFR "
            "§ 43.9 is completed. Every entry and linked FRACAS corrective action report must "
            "contain: (1) a description or reference to FAA-acceptable technical data (AMM/SRM/"
            "AD) for the work performed, (2) the date of completion, (3) the name of the "
            "person performing the work, and (4) the signature, FAA certificate number, and "
            "kind of certificate (A&P, IA, or Part 145 Repair Station) of the person approving "
            "the work for RTS. Under 14 CFR § 43.11(b), if an aircraft is found unairworthy "
            "during inspection, the certificated technician must issue a signed, dated list "
            "of discrepancies and unairworthy items to the owner/operator and prohibit flight "
            "until all airworthiness discrepancies are cleared and signed off."
        ),
    ),
    SOPChunk(
        doc_id="FAA-30B-CH12-AVN",
        source="FAA-H-8083-30B Ch. 12",
        title="Aircraft Electrical & Avionics LRU Fault Isolation, Bus Integrity & Continuity Testing",
        ata_chapters=["ATA 24", "ATA 34", "ATA 34 - Navigation / Avionics"],
        keywords=[
            "avionics",
            "electrical",
            "lru",
            "transponder",
            "navigation",
            "arinc",
            "bus",
            "continuity",
            "bonding",
            "circuit",
            "breaker",
            "connector",
            "pin",
            "voltage",
            "lru-avn-999",
        ],
        regulation_ref="FAA-H-8083-30B Ch. 12 (Aircraft Electrical Systems) / 14 CFR § 43.13",
        content=(
            "FAA-H-8083-30B Chapter 12 (Aircraft Electrical Systems & Avionics Isolation): "
            "Before condemning a suspected Line Replaceable Unit (LRU) such as a flight "
            "management computer, inertial reference unit, or avionics bus controller, isolate "
            "the aircraft power bus, pull and collar affected circuit breakers, and verify "
            "28 VDC / 115 VAC 400 Hz input power and chassis bonding resistance. Inspect "
            "rack-and-panel ARINC connectors for bent pins, moisture ingress, and backshell "
            "strain relief. Perform point-to-point harness continuity and insulation-resistance "
            "checks before installing a serviceable replacement LRU and executing Built-In "
            "Test Equipment (BITE) operational verification per the AMM."
        ),
    ),
]
