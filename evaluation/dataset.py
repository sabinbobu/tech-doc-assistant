"""
Ground truth evaluation dataset for the Technical Documentation Assistant.

WHY WE HAND-CRAFT THIS:
Automated datasets have subtle errors. For a portfolio project,
hand-crafted questions signal that you actually understand the domain
and took evaluation seriously — not just ran a script.

Each entry has:
- question:         what a real user would ask
- ground_truth:      the correct answer based on the actual document
- category:          type of question (definition, process, classification)
                     useful for analyzing WHERE your system fails
- gold_doc:          the source PDF filename that actually answers this question
- gold_pages:        the 1-indexed page number(s) within gold_doc that contain
                     the answer. Read directly from the source PDF, not
                     guessed — every entry below was verified against the
                     actual extracted page text before being recorded.
                     Lets evaluation/retrieval_metrics.py compute recall@k,
                     MRR, and nDCG deterministically (did retrieval actually
                     surface the right page?) instead of relying only on
                     RAGAS's slower, LLM-judged, non-deterministic scoring.
- identifier_heavy:  True if the question's answer hinges on an exact MISRA
                     term or spec value (a category name like "Mandatory",
                     a defined term like "GEP", a spec number) that dense
                     embedding search can blur but BM25's exact-term
                     matching should catch. Lets Phase 2's compare.py check
                     whether hybrid search is actually helping where theory
                     predicts it should, not just in aggregate.
- answerable:        False when no corpus document holds the answer. gold_doc is
                     then the document a user would expect to hold it and
                     gold_pages is empty; the right behaviour is to abstain.
- split:             "dev" or "heldout". The held-out split is frozen and is
                     never used while tuning: no prompt, threshold, chunking or
                     retrieval change may be chosen by looking at it. The first
                     36 questions are "dev" because tuning already used them.
- table:             True if the answer is read from a spec or ratings table.

HOW TO EXTEND THIS:
Read the PDF, find important concepts, write questions as if you're a
developer who just joined a project using MISRA (or a customer with this
Epson printer, or an engineer reading one of these datasheets). Verify
gold_pages against the actual document — don't guess. For an unanswerable
question, search the text of every corpus PDF first.
"""

EVALUATION_DATASET = [
    # ── Original 8 (MISRA-Compliance-2020.pdf) — gold_pages/gold_doc/
    #    identifier_heavy added retroactively; question/ground_truth/category
    #    are unchanged from the original hand-written set.
    {
        "question": "What is a deviation in MISRA compliance?",
        "ground_truth": (
            "A deviation is a formal process that permits a project to use a guideline "
            "in a manner different from that specified. Deviations must be documented "
            "and authorized before the software is released."
        ),
        "category": "definition",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [20, 38],
        "identifier_heavy": False,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What are the categories of MISRA guidelines?",
        "ground_truth": (
            "MISRA guidelines have three categories: Mandatory, Required and Advisory. "
            "Mandatory guidelines may never be violated. Required guidelines may only be "
            "violated when supported by a deviation. Advisory guidelines are recommendations "
            "whose violations are identified but need no deviation."
        ),
        "category": "classification",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [23],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What is a violation in the context of MISRA compliance?",
        "ground_truth": (
            "A violation occurs when source code does not comply with a MISRA guideline. "
            "Violations of Mandatory guidelines cannot be permitted under any circumstances. "
            "Violations of Advisory guidelines may be permitted through the deviation process."
        ),
        "category": "definition",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [20, 39],
        "identifier_heavy": False,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What is required to claim MISRA compliance for a software component?",
        "ground_truth": (
            "To claim MISRA compliance, all Mandatory guidelines must be followed with zero "
            "violations. Any deviations from Advisory guidelines must be formally documented "
            "and authorized. A compliance summary should record the guidelines checked, "
            "tools used, and any deviations or violations."
        ),
        "category": "process",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [28, 31],
        "identifier_heavy": False,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What is a permit in MISRA compliance?",
        "ground_truth": (
            "A permit is an authorization that allows a specific deviation from a guideline "
            "within a defined scope. Permits must be documented and approved, and they apply "
            "only to the specific context for which they were granted."
        ),
        "category": "definition",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [20, 21, 38],
        "identifier_heavy": False,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "Can a mandatory MISRA guideline be deviated from?",
        "ground_truth": (
            "No. Mandatory guidelines shall always be complied with. There is no deviation "
            "process for Mandatory guidelines — they represent absolute requirements that "
            "cannot be relaxed under any circumstances."
        ),
        "category": "process",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [23],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What should a MISRA compliance summary document contain?",
        "ground_truth": (
            "A compliance summary should document the scope of the compliance claim, "
            "which guidelines were checked, what analysis tools were used, any deviations "
            "that were granted, and any violations that were found and their resolution."
        ),
        "category": "process",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [29, 30],
        "identifier_heavy": False,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What is the difference between a guideline and a rule in MISRA?",
        "ground_truth": (
            "In MISRA, a guideline is the general term for any MISRA requirement, "
            "which includes both rules and directives. Rules are specific, statically "
            "checkable requirements. Directives are requirements where full compliance "
            "checking may require additional information beyond the source code alone."
        ),
        "category": "definition",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [16, 38, 39],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    # ── New MISRA-Compliance-2020.pdf questions ──
    {
        "question": "What is a guideline enforcement plan (GEP)?",
        "ground_truth": (
            "A guideline enforcement plan (GEP) lists each guideline within The Guidelines "
            "and is produced to indicate how compliance with the guidelines is to be "
            "checked. The supplier makes the GEP available to the acquirer so the "
            "suitability and robustness of the checking undertaken can be assessed."
        ),
        "category": "definition",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [16],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What are the two types of analysis scope for a MISRA rule?",
        "ground_truth": (
            "The analysis scope of each MISRA rule is described as either 'Single "
            "Translation Unit' or 'System'. Many rules can be checked by examining each "
            "translation unit in isolation; some can only be fully checked by analysing "
            "the entire system's source code."
        ),
        "category": "classification",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [16],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What does it mean for a MISRA rule to be undecidable?",
        "ground_truth": (
            "When a rule is undecidable, no analysis tool, however sophisticated, can "
            "guarantee to respond unequivocally to whether code complies with it in "
            "every situation. A tool may report 'Yes', 'No', or in many cases only "
            "'Possibly'."
        ),
        "category": "definition",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [19],
        "identifier_heavy": False,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What information should a deviation record include?",
        "ground_truth": (
            "A deviation record should include: the guideline(s) being violated; a "
            "concise description of the circumstances in which the violation is "
            "acceptable; the reason the deviation is required; background information "
            "explaining the context and language issues; and a set of requirements "
            "including risk assessment procedures and precautions to be observed."
        ),
        "category": "process",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [20],
        "identifier_heavy": False,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What are the three sources from which deviation permits may originate?",
        "ground_truth": (
            "Deviation permits may originate from three sources: public deviation "
            "permits published by MISRA, acquirer deviation permits produced by an "
            "acquirer, and supplier deviation permits produced by a supplier."
        ),
        "category": "classification",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [21],
        "identifier_heavy": False,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What are the acceptable reasons for justifying a MISRA deviation?",
        "ground_truth": (
            "A deviation may be justified for one of four reasons: Code quality (the "
            "guideline compromises another aspect of software quality), Access to "
            "hardware (compiler-specific extensions needed for low-level hardware "
            "access), Adopted code integration (translation units compliant in "
            "isolation become non-compliant when combined), and Non-compliant adopted "
            "code (adopted code was never developed with MISRA compliance as an "
            "objective)."
        ),
        "category": "classification",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [21, 22],
        "identifier_heavy": False,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "Can a Mandatory guideline be re-categorized to a different category?",
        "ground_truth": (
            "No. A Mandatory guideline may not be re-categorized in any way. A Required "
            "guideline may not be re-categorized as Advisory or Disapplied, but may be "
            "re-categorized as Mandatory."
        ),
        "category": "process",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [23],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": (
            "What happens to violations of a guideline that has been re-categorized as Disapplied?"
        ),
        "ground_truth": (
            "Violations of guidelines which have been re-categorized as Disapplied are "
            "disregarded altogether — they do not need to be identified or supported by "
            "a deviation."
        ),
        "category": "definition",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [23, 24],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What is adopted code, and how does it differ from native code?",
        "ground_truth": (
            "Adopted code is code derived from outside the scope of the current project "
            "(e.g. the Standard Library, device drivers, middleware, third-party "
            "libraries, automatically generated code, or legacy code) which may or may "
            "not have been developed to comply with The Guidelines. Native code is code "
            "developed within the scope of the current project, developed so as to "
            "comply with The Guidelines applied to the project."
        ),
        "category": "definition",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [25, 39],
        "identifier_heavy": False,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "Is Standard Library code required to comply with MISRA Guidelines?",
        "ground_truth": (
            "No. As it is part of the compiler's implementation and its functionality is "
            "defined in The Standard, Standard Library code is not required to comply "
            "with MISRA Guidelines. However, guidelines that rely on the interface "
            "provided by standard header declarations and macros are still applicable."
        ),
        "category": "definition",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [27],
        "identifier_heavy": False,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": (
            "What are the four levels of compliance that can be claimed in a guideline "
            "compliance summary?"
        ),
        "ground_truth": (
            "The four levels of compliance that may be claimed for a guideline are: "
            "Compliant (no violations), Deviations (violations supported by "
            "deviations), Violations (violations not supported by deviations), and "
            "Disapplied (no checks were made for compliance)."
        ),
        "category": "classification",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [29],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": (
            "What artefacts must a supplier deliver to the acquirer to support a claim "
            "of MISRA compliance?"
        ),
        "ground_truth": (
            "On completion of a project, the supplier shall make available: the "
            "guideline enforcement plan (and supporting documentation if requested); "
            "the guideline compliance summary; details of all approved deviation "
            "permits used; and deviation records covering all violations of guidelines "
            "re-categorized as Required."
        ),
        "category": "process",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [30, 31],
        "identifier_heavy": False,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What is a guideline re-categorization plan (GRP)?",
        "ground_truth": (
            "A guideline re-categorization plan is a policy agreed between the acquirer "
            "and the supplier at the outset of a project, whereby the MISRA category "
            "assigned to each guideline is reviewed and in some cases superseded by a "
            "more stringent category, determining how The Guidelines are to be applied "
            "to the project."
        ),
        "category": "definition",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [23, 38],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What are the sources adopted code is typically derived from?",
        "ground_truth": (
            "Adopted code is typically derived from: the Standard Library, device "
            "driver files, middleware, third-party libraries, automatically generated "
            "code, and legacy code."
        ),
        "category": "classification",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [25],
        "identifier_heavy": False,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    # ── New EpsonPrinterDocumentation.pdf questions ──
    {
        "question": "What should you do if the ink level is below the lower line on an ink tank?",
        "ground_truth": (
            "You need to refill the ink tank, filling it to the upper line. Continued "
            "use of the product when the ink level is below the lower line could damage "
            "the product."
        ),
        "category": "process",
        "gold_doc": "EpsonPrinterDocumentation.pdf",
        "gold_pages": [108, 109],
        "identifier_heavy": False,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "How do you check the printer's nozzles using the product's buttons?",
        "ground_truth": (
            "Turn the product off, load a few sheets of plain paper, then hold down the "
            "stop button and press the power button to turn the product on. Release "
            "both buttons when the product turns on, and it will print a nozzle check "
            "pattern. Check the printed pattern for gaps in the lines — if there are "
            "gaps or the pattern is faint, the print head needs cleaning."
        ),
        "category": "process",
        "gold_doc": "EpsonPrinterDocumentation.pdf",
        "gold_pages": [119, 120],
        "identifier_heavy": False,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": (
            "What does it mean if the printer's power light is flashing and the ink light is on?"
        ),
        "ground_truth": (
            "It means an error occurred during firmware updating. You should connect "
            "the product using a USB cable and try updating the firmware again; if the "
            "error continues, contact Epson for support."
        ),
        "category": "definition",
        "gold_doc": "EpsonPrinterDocumentation.pdf",
        "gold_pages": [139],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What should you do if the paper light on the printer is flashing?",
        "ground_truth": (
            "A flashing paper light means paper is jammed in the product. Remove the "
            "jammed paper and press the B&W copy button or the color copy button to "
            "clear the error."
        ),
        "category": "process",
        "gold_doc": "EpsonPrinterDocumentation.pdf",
        "gold_pages": [138],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What should you do if multiple pages feed into the printer at once?",
        "ground_truth": "Remove the paper, fan the edges to separate the sheets, and reload it.",
        "category": "process",
        "gold_doc": "EpsonPrinterDocumentation.pdf",
        "gold_pages": [143],
        "identifier_heavy": False,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What is the scanning resolution of the L220's scanner?",
        "ground_truth": "600 dpi for the main scan and 1200 dpi for the sub scan.",
        "category": "definition",
        "gold_doc": "EpsonPrinterDocumentation.pdf",
        "gold_pages": [169],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": True,
    },
    {
        "question": "What interface does the printer use to connect to a computer?",
        "ground_truth": "Hi-Speed USB (Device Class for computers).",
        "category": "definition",
        "gold_doc": "EpsonPrinterDocumentation.pdf",
        "gold_pages": [172],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": True,
    },
    {
        "question": "What is the operating temperature range for the printer?",
        "ground_truth": "50 to 95 °F (10 to 35 °C).",
        "category": "definition",
        "gold_doc": "EpsonPrinterDocumentation.pdf",
        "gold_pages": [172],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": True,
    },
    # ── New infineon-bts7200-2epa-datasheet-en.pdf questions ──
    {
        "question": "What is the absolute maximum supply voltage (VS) rating for the BTS7200-2EPA?",
        "ground_truth": (
            "The absolute maximum Power Supply Voltage (VS) is 28 V (minimum -0.3 V), "
            "per Table 3, Absolute Maximum Ratings - General. Stresses above the listed "
            "absolute maximum ratings may cause permanent damage to the device."
        ),
        "category": "definition",
        "gold_doc": "infineon-bts7200-2epa-datasheet-en.pdf",
        "gold_pages": [10, 11],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": True,
    },
    {
        "question": (
            "What sense resistor (RSENSE) value is required between the IS pin and "
            "ground for current diagnosis?"
        ),
        "ground_truth": (
            "RSENSE must be connected between the IS pin and module ground, with a "
            "value higher than 820 Ω (or 400 Ω when a central Reverse Battery "
            "protection is present on the battery feed) to limit power losses in the "
            "sense circuitry. A typical value is RSENSE = 1.2 kΩ."
        ),
        "category": "definition",
        "gold_doc": "infineon-bts7200-2epa-datasheet-en.pdf",
        "gold_pages": [45],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What are the three operation modes of the BTS7200-2EPA?",
        "ground_truth": "Sleep mode, Active mode, and Stand-by mode.",
        "category": "classification",
        "gold_doc": "infineon-bts7200-2epa-datasheet-en.pdf",
        "gold_pages": [18],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What fault conditions does the BTS7200-2EPA protect against?",
        "ground_truth": (
            "The device is protected against Overtemperature, Overload, Reverse "
            "Battery, and Overvoltage. Overtemperature and Overload protections work "
            "whenever the device is not in Sleep mode; Overvoltage protection works "
            "in all operation modes; Reverse Battery protection works when the GND "
            "and VS pins are reverse supplied."
        ),
        "category": "classification",
        "gold_doc": "infineon-bts7200-2epa-datasheet-en.pdf",
        "gold_pages": [33],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What does the DEN pin do?",
        "ground_truth": (
            "DEN is the Diagnostic Enable pin: a 'high'-active digital signal that "
            "enables device diagnosis and clears the protection counter of the "
            "channel selected with the DSEL pin. If unused, it should be connected "
            "via a 10 kΩ resistor to GND or module ground."
        ),
        "category": "definition",
        "gold_doc": "infineon-bts7200-2epa-datasheet-en.pdf",
        "gold_pages": [9],
        "identifier_heavy": False,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": (
            "What is the minimum supply voltage needed for the BTS7200-2EPA to "
            "switch ON, and what is the minimum voltage during cranking?"
        ),
        "ground_truth": (
            "The minimum operating voltage at switch ON is VS(OP) = 4.1 V, and the "
            "minimum operating voltage during cranking is VS(UV) = 3.1 V."
        ),
        "category": "definition",
        "gold_doc": "infineon-bts7200-2epa-datasheet-en.pdf",
        "gold_pages": [5],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": True,
    },
    # ── st-stm32f103c8-datasheet.pdf ──
    {
        "question": "What is the maximum CPU frequency of the STM32F103x8?",
        "ground_truth": "72 MHz.",
        "category": "definition",
        "gold_doc": "st-stm32f103c8-datasheet.pdf",
        "gold_pages": [1, 9, 10],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": False,
    },
    {
        "question": "How much SRAM does the STM32F103xB have?",
        "ground_truth": "20 Kbytes of SRAM.",
        "category": "definition",
        "gold_doc": "st-stm32f103c8-datasheet.pdf",
        "gold_pages": [1, 9, 10, 14],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "How many GPIOs and CAN interfaces does the STM32F103Cx variant provide?",
        "ground_truth": "The STM32F103Cx provides 37 GPIOs and 1 CAN interface.",
        "category": "definition",
        "gold_doc": "st-stm32f103c8-datasheet.pdf",
        "gold_pages": [10],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": (
            "What is the absolute maximum external main supply voltage (VDD - VSS) of the "
            "STM32F103?"
        ),
        "ground_truth": "-0.3 V minimum to 4.0 V maximum.",
        "category": "definition",
        "gold_doc": "st-stm32f103c8-datasheet.pdf",
        "gold_pages": [37],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": (
            "What is the maximum total current into the VDD/VDDA power lines of the STM32F103?"
        ),
        "ground_truth": "150 mA.",
        "category": "definition",
        "gold_doc": "st-stm32f103c8-datasheet.pdf",
        "gold_pages": [37],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": True,
    },
    {
        "question": "What is the minimum VDDA of the STM32F103 when the ADC is used?",
        "ground_truth": "2.4 V (maximum 3.6 V).",
        "category": "definition",
        "gold_doc": "st-stm32f103c8-datasheet.pdf",
        "gold_pages": [15, 38, 74],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": (
            "What are the typical falling-edge and rising-edge power on/power down reset "
            "thresholds of the STM32F103?"
        ),
        "ground_truth": "Typically 1.88 V on the falling edge and 1.92 V on the rising edge.",
        "category": "definition",
        "gold_doc": "st-stm32f103c8-datasheet.pdf",
        "gold_pages": [39],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": (
            "What is the typical value of the STM32F103 embedded internal reference voltage "
            "VREFINT?"
        ),
        "ground_truth": "1.20 V.",
        "category": "definition",
        "gold_doc": "st-stm32f103c8-datasheet.pdf",
        "gold_pages": [40],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": True,
    },
    {
        "question": "How long does the STM32F103 typically take to wake up from Standby mode?",
        "ground_truth": "50 microseconds.",
        "category": "definition",
        "gold_doc": "st-stm32f103c8-datasheet.pdf",
        "gold_pages": [56],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": "What is the minimum flash memory endurance of the STM32F103?",
        "ground_truth": "10 kcycles.",
        "category": "definition",
        "gold_doc": "st-stm32f103c8-datasheet.pdf",
        "gold_pages": [57],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": (
            "What is the typical value of the weak pull-up equivalent resistor on STM32F103 I/O "
            "pins?"
        ),
        "ground_truth": "40 kOhm (30 kOhm minimum, 50 kOhm maximum).",
        "category": "definition",
        "gold_doc": "st-stm32f103c8-datasheet.pdf",
        "gold_pages": [61],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": True,
    },
    {
        "question": "What are the three boot options of the STM32F103?",
        "ground_truth": (
            "Boot from user flash, boot from system memory, or boot from embedded SRAM, "
            "selected by the boot pins at startup."
        ),
        "category": "classification",
        "gold_doc": "st-stm32f103c8-datasheet.pdf",
        "gold_pages": [15],
        "identifier_heavy": False,
        "answerable": True,
        "split": "heldout",
        "table": False,
    },
    {
        "question": "What low-power modes does the STM32F103 support?",
        "ground_truth": "Sleep mode, Stop mode and Standby mode.",
        "category": "classification",
        "gold_doc": "st-stm32f103c8-datasheet.pdf",
        "gold_pages": [16],
        "identifier_heavy": False,
        "answerable": True,
        "split": "heldout",
        "table": False,
    },
    {
        "question": (
            "How many backup registers does the STM32F103 have and how much application data "
            "can they hold?"
        ),
        "ground_truth": (
            "Ten 16-bit backup registers storing 20 bytes of user application data when VDD "
            "power is not present."
        ),
        "category": "definition",
        "gold_doc": "st-stm32f103c8-datasheet.pdf",
        "gold_pages": [17],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": False,
    },
    {
        "question": "What is the maximum CAN bit rate of the STM32F103 bxCAN peripheral?",
        "ground_truth": "Up to 1 Mbit/s, compliant with CAN specifications 2.0A and B (active).",
        "category": "definition",
        "gold_doc": "st-stm32f103c8-datasheet.pdf",
        "gold_pages": [19],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": (
            "How many maskable interrupt channels and priority levels does the STM32F103 NVIC "
            "handle?"
        ),
        "ground_truth": (
            "Up to 43 maskable interrupt channels (not including the 16 Cortex-M3 interrupt "
            "lines) and 16 priority levels."
        ),
        "category": "definition",
        "gold_doc": "st-stm32f103c8-datasheet.pdf",
        "gold_pages": [14],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": False,
    },
    # ── ti-tcan1042-q1-datasheet.pdf ──
    {
        "question": (
            "What is the bus fault protection voltage of the TCAN1042 H variants compared with "
            "non-H variants?"
        ),
        "ground_truth": "+/-70 V for H variants and +/-58 V for non-H variants.",
        "category": "definition",
        "gold_doc": "ti-tcan1042-q1-datasheet.pdf",
        "gold_pages": [1, 4, 6],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": "What is the absolute maximum VCC supply voltage of the TCAN1042-Q1?",
        "ground_truth": "7 V (minimum -0.3 V).",
        "category": "definition",
        "gold_doc": "ti-tcan1042-q1-datasheet.pdf",
        "gold_pages": [6],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": "What is the recommended VCC operating range of the TCAN1042-Q1 transceiver?",
        "ground_truth": "4.5 V to 5.5 V.",
        "category": "definition",
        "gold_doc": "ti-tcan1042-q1-datasheet.pdf",
        "gold_pages": [8, 29],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": True,
    },
    {
        "question": (
            "At what junction temperature does the TCAN1042 thermal shutdown trigger, and what "
            "is its hysteresis?"
        ),
        "ground_truth": "Thermal shutdown temperature 170 degrees C with 5 degrees C hysteresis.",
        "category": "definition",
        "gold_doc": "ti-tcan1042-q1-datasheet.pdf",
        "gold_pages": [8],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": "What is the minimum and maximum TXD dominant timeout of the TCAN1042?",
        "ground_truth": "tTXD_DTO is 1.2 ms minimum and 3.8 ms maximum.",
        "category": "definition",
        "gold_doc": "ti-tcan1042-q1-datasheet.pdf",
        "gold_pages": [12],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": "What are the maximum total loop delays from TXD to RXD for the TCAN1042?",
        "ground_truth": "160 ns recessive to dominant and 175 ns dominant to recessive.",
        "category": "definition",
        "gold_doc": "ti-tcan1042-q1-datasheet.pdf",
        "gold_pages": [12],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": True,
    },
    {
        "question": "What are the falling undervoltage detection limits on VCC for the TCAN1042?",
        "ground_truth": "3.8 V minimum, 4.0 V typical, 4.25 V maximum.",
        "category": "definition",
        "gold_doc": "ti-tcan1042-q1-datasheet.pdf",
        "gold_pages": [9],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": "What is the minimum differential input resistance of the TCAN1042 receiver?",
        "ground_truth": "30 kOhm (maximum 80 kOhm).",
        "category": "definition",
        "gold_doc": "ti-tcan1042-q1-datasheet.pdf",
        "gold_pages": [11, 26],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": (
            "What is the HBM ESD rating of the TCAN1042 CANH and CANL pins with respect to GND?"
        ),
        "ground_truth": "+/-16000 V (HBM classification level 3B).",
        "category": "definition",
        "gold_doc": "ti-tcan1042-q1-datasheet.pdf",
        "gold_pages": [6],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": True,
    },
    {
        "question": "How do you put the TCAN1042 into Standby mode?",
        "ground_truth": (
            "Set the STB terminal high; the driver and normal receiver are disabled and only "
            "the low power receiver monitors the bus."
        ),
        "category": "process",
        "gold_doc": "ti-tcan1042-q1-datasheet.pdf",
        "gold_pages": [22, 23],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": False,
    },
    {
        "question": "What does the TCAN1042 wake-up pattern (WUP) consist of?",
        "ground_truth": (
            "A filtered dominant pulse, followed by a filtered recessive pulse, followed by a "
            "second filtered dominant pulse."
        ),
        "category": "definition",
        "gold_doc": "ti-tcan1042-q1-datasheet.pdf",
        "gold_pages": [24],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": False,
    },
    {
        "question": "What happens to the TCAN1042 if the TXD or STB terminals are left floating?",
        "ground_truth": (
            "Internal pull-ups force TXD to a recessive input level and force the device into "
            "low power Standby mode via STB."
        ),
        "category": "definition",
        "gold_doc": "ti-tcan1042-q1-datasheet.pdf",
        "gold_pages": [20],
        "identifier_heavy": False,
        "answerable": True,
        "split": "heldout",
        "table": False,
    },
    {
        "question": "What supply capacitors are recommended for the TCAN1042?",
        "ground_truth": (
            "A bulk capacitance of typically 4.7 uF near the transceiver VCC supply and a "
            "typical 0.1 uF bypass capacitor as close as possible to the VCC and VIO terminals."
        ),
        "category": "process",
        "gold_doc": "ti-tcan1042-q1-datasheet.pdf",
        "gold_pages": [29],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": (
            "What maximum bus length and stub length does ISO 11898-2 specify, according to the "
            "TCAN1042 datasheet?"
        ),
        "ground_truth": "A maximum bus length of 40 m and a maximum stub length of 0.3 m.",
        "category": "definition",
        "gold_doc": "ti-tcan1042-q1-datasheet.pdf",
        "gold_pages": [26],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": False,
    },
    # ── ti-tps7b69-q1-datasheet.pdf ──
    {
        "question": "What is the maximum output current of the TPS7B69xx-Q1 regulator?",
        "ground_truth": "150 mA.",
        "category": "definition",
        "gold_doc": "ti-tps7b69-q1-datasheet.pdf",
        "gold_pages": [1, 5, 10, 12],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": False,
    },
    {
        "question": "What fixed output voltage options does the TPS7B69xx-Q1 come in?",
        "ground_truth": "2.5 V (TPS7B6925-Q1), 3.3 V (TPS7B6933-Q1) and 5 V (TPS7B6950-Q1).",
        "category": "classification",
        "gold_doc": "ti-tps7b69-q1-datasheet.pdf",
        "gold_pages": [1, 10, 12],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What is the typical and maximum quiescent current of the TPS7B69xx-Q1?",
        "ground_truth": "15 uA typical at light loads and 25 uA maximum.",
        "category": "definition",
        "gold_doc": "ti-tps7b69-q1-datasheet.pdf",
        "gold_pages": [1, 5],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": "What is the absolute maximum unregulated input voltage on the TPS7B69 IN pin?",
        "ground_truth": "45 V (withstands 45 V for 200 ms); minimum -0.3 V.",
        "category": "definition",
        "gold_doc": "ti-tps7b69-q1-datasheet.pdf",
        "gold_pages": [4],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": "What output capacitance and ESR range does the TPS7B69xx-Q1 require?",
        "ground_truth": (
            "An effective output capacitance of 2.2 to 100 uF with ESR from 1 mOhm to 2 Ohm."
        ),
        "category": "definition",
        "gold_doc": "ti-tps7b69-q1-datasheet.pdf",
        "gold_pages": [4, 10, 12, 13],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": (
            "What is the junction-to-ambient thermal resistance of the TPS7B69 in the SOT-223 "
            "and SOT-23 packages?"
        ),
        "ground_truth": (
            "64.2 degrees C/W for the 4-pin SOT-223 (DCY) and 210.4 degrees C/W for the 5-pin "
            "SOT-23 (DBV)."
        ),
        "category": "definition",
        "gold_doc": "ti-tps7b69-q1-datasheet.pdf",
        "gold_pages": [4],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": "What is the dropout voltage of the 5-V TPS7B6950 at 100 mA load?",
        "ground_truth": "450 mV typical, 800 mV maximum.",
        "category": "definition",
        "gold_doc": "ti-tps7b69-q1-datasheet.pdf",
        "gold_pages": [5],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": True,
    },
    {
        "question": (
            "What is the output current limit range of the TPS7B69 with OUT shorted to ground?"
        ),
        "ground_truth": "150 mA to 500 mA.",
        "category": "definition",
        "gold_doc": "ti-tps7b69-q1-datasheet.pdf",
        "gold_pages": [5],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": (
            "What is the thermal shutdown temperature of the TPS7B69xx-Q1 and its hysteresis?"
        ),
        "ground_truth": "175 degrees C junction shutdown temperature with 25 degrees C hysteresis.",
        "category": "definition",
        "gold_doc": "ti-tps7b69-q1-datasheet.pdf",
        "gold_pages": [5],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": True,
    },
    {
        "question": "Which pin number is not connected on the SOT-23 version of the TPS7B69?",
        "ground_truth": "Pin 2 is the NC (no internal connection) pin on the 5-pin SOT-23 package.",
        "category": "definition",
        "gold_doc": "ti-tps7b69-q1-datasheet.pdf",
        "gold_pages": [3],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": "How is the power dissipation of the TPS7B69 calculated?",
        "ground_truth": (
            "PD = IO x (VI - VO) + IQ x VI; because IQ is much smaller than IO, the IQ x VI "
            "term can be ignored."
        ),
        "category": "process",
        "gold_doc": "ti-tps7b69-q1-datasheet.pdf",
        "gold_pages": [13],
        "identifier_heavy": False,
        "answerable": True,
        "split": "heldout",
        "table": False,
    },
    {
        "question": "Where should the capacitors be placed when laying out a TPS7B69 board?",
        "ground_truth": (
            "As close as possible to the device and on the same side of the PCB as the "
            "regulator, avoiding long traces."
        ),
        "category": "process",
        "gold_doc": "ti-tps7b69-q1-datasheet.pdf",
        "gold_pages": [14],
        "identifier_heavy": False,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    # ── infineon-bts7200-2epa-datasheet-en.pdf ──
    {
        "question": "What is the nominal load current of the BTS7200-2EPA at 85 degrees C ambient?",
        "ground_truth": "1.2 A.",
        "category": "definition",
        "gold_doc": "infineon-bts7200-2epa-datasheet-en.pdf",
        "gold_pages": [5],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": (
            "What is the maximum ON-state resistance of the BTS7200-2EPA at a junction "
            "temperature of 150 degrees C?"
        ),
        "ground_truth": "RDS(ON)_150 is 120 mOhm.",
        "category": "definition",
        "gold_doc": "infineon-bts7200-2epa-datasheet-en.pdf",
        "gold_pages": [5, 31],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": True,
    },
    {
        "question": (
            "What is the maximum single pulse energy dissipation of a BTS7200-2EPA power stage?"
        ),
        "ground_truth": "EAS = 13.5 mJ.",
        "category": "definition",
        "gold_doc": "infineon-bts7200-2epa-datasheet-en.pdf",
        "gold_pages": [12],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": "What is the supply voltage range for normal operation of the BTS7200-2EPA?",
        "ground_truth": "VS(NOR) is 6 V to 18 V, with 13.5 V typical.",
        "category": "definition",
        "gold_doc": "infineon-bts7200-2epa-datasheet-en.pdf",
        "gold_pages": [12],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": (
            "What is the typical junction-to-ambient thermal resistance of the BTS7200-2EPA?"
        ),
        "ground_truth": "RthJA is 34.6 K/W.",
        "category": "definition",
        "gold_doc": "infineon-bts7200-2epa-datasheet-en.pdf",
        "gold_pages": [13],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": "When does the BTS7200-2EPA enter Sleep mode?",
        "ground_truth": (
            "When all digital input pins (INn, DEN, DSEL) are low; the device can only enter "
            "Sleep mode if the protection is not active (counter = 0)."
        ),
        "category": "definition",
        "gold_doc": "infineon-bts7200-2epa-datasheet-en.pdf",
        "gold_pages": [19],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": False,
    },
    {
        "question": (
            "How do you de-latch a BTS7200-2EPA channel that has latched OFF after repeated faults?"
        ),
        "ground_truth": (
            "Set the input pin low for longer than tDELAY(CR), which also resets the internal "
            "retry counter."
        ),
        "category": "process",
        "gold_doc": "infineon-bts7200-2epa-datasheet-en.pdf",
        "gold_pages": [37],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "How does the BTS7200-2EPA select between its two overload current thresholds?",
        "ground_truth": (
            "Automatically from the voltage VDS across the power DMOS: IL(OVL0) when VDS < 13 V "
            "and IL(OVL1) when VDS > 22 V."
        ),
        "category": "definition",
        "gold_doc": "infineon-bts7200-2epa-datasheet-en.pdf",
        "gold_pages": [35],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": False,
    },
    # ── EpsonPrinterDocumentation.pdf ──
    {
        "question": (
            "What is the largest original you can place on the scanner glass of the Epson printer?"
        ),
        "ground_truth": "Letter (8.5 x 11 inches) or A4 (8.3 x 11.7 inches).",
        "category": "definition",
        "gold_doc": "EpsonPrinterDocumentation.pdf",
        "gold_pages": [28, 169],
        "identifier_heavy": False,
        "answerable": True,
        "split": "heldout",
        "table": False,
    },
    {
        "question": "What is the maximum number of copies you can make using the copy buttons?",
        "ground_truth": (
            "Up to 20 copies, pressing the button once per copy at intervals of less than one "
            "second."
        ),
        "category": "process",
        "gold_doc": "EpsonPrinterDocumentation.pdf",
        "gold_pages": [30],
        "identifier_heavy": True,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": "How do you copy in draft mode without a computer?",
        "ground_truth": (
            "Press and hold the B&W copy or color copy button, then press the stop button "
            "within 3 seconds."
        ),
        "category": "process",
        "gold_doc": "EpsonPrinterDocumentation.pdf",
        "gold_pages": [30],
        "identifier_heavy": False,
        "answerable": True,
        "split": "heldout",
        "table": False,
    },
    {
        "question": (
            "What should you do if print quality has not improved after cleaning the print head "
            "three times?"
        ),
        "ground_truth": (
            "Turn off the product and wait at least 12 hours, then check the nozzles and clean "
            "again; if quality still does not improve, flush the ink tubes."
        ),
        "category": "process",
        "gold_doc": "EpsonPrinterDocumentation.pdf",
        "gold_pages": [123, 126],
        "identifier_heavy": False,
        "answerable": True,
        "split": "heldout",
        "table": False,
    },
    {
        "question": "How much does the Epson printer weigh?",
        "ground_truth": "9.5 lb (4.3 kg) without ink or power cord.",
        "category": "definition",
        "gold_doc": "EpsonPrinterDocumentation.pdf",
        "gold_pages": [171],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": (
            "What is the approximate power consumption of the printer while printing and in "
            "sleep mode?"
        ),
        "ground_truth": (
            "Approximately 12 W while printing (ISO/IEC24712) and approximately 0.8 W in sleep "
            "mode."
        ),
        "category": "definition",
        "gold_doc": "EpsonPrinterDocumentation.pdf",
        "gold_pages": [171],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": "What weight of plain paper does the printer support?",
        "ground_truth": "17 lb (64 g/m2) to 24 lb (90 g/m2).",
        "category": "definition",
        "gold_doc": "EpsonPrinterDocumentation.pdf",
        "gold_pages": [25, 167],
        "identifier_heavy": True,
        "answerable": True,
        "split": "heldout",
        "table": True,
    },
    {
        "question": (
            "Within what time should ink be used after removing the seal from an ink bottle?"
        ),
        "ground_truth": "Within 6 months for best results.",
        "category": "definition",
        "gold_doc": "EpsonPrinterDocumentation.pdf",
        "gold_pages": [170],
        "identifier_heavy": False,
        "answerable": True,
        "split": "dev",
        "table": True,
    },
    # ── MISRA-Compliance-2020.pdf ──
    {
        "question": (
            "What issues does a software style guide typically cover according to MISRA Compliance?"
        ),
        "ground_truth": (
            "Code layout and indenting, layout of braces and block structures, naming "
            "conventions, use of comments, and file header information such as company name and "
            "copyright notice."
        ),
        "category": "classification",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [11],
        "identifier_heavy": False,
        "answerable": True,
        "split": "heldout",
        "table": False,
    },
    {
        "question": (
            "What information about each analysis tool must be recorded in support of the "
            "guideline enforcement plan?"
        ),
        "ground_truth": (
            "The tool version, data and/or configuration files used, options used when invoking "
            "it, and evidence that it can detect violations of the guidelines it is to check."
        ),
        "category": "process",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [17],
        "identifier_heavy": False,
        "answerable": True,
        "split": "heldout",
        "table": False,
    },
    {
        "question": (
            "What are the categories of messages produced by the compliance checking process?"
        ),
        "ground_truth": (
            "Correct diagnosis of a violation, diagnosis of a possible violation, false "
            "diagnosis of a violation, and diagnosis of a genuine issue that is not a "
            "violation."
        ),
        "category": "classification",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [17],
        "identifier_heavy": False,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    {
        "question": (
            "What options does a team have when adopted code is only available in binary form?"
        ),
        "ground_truth": (
            "The supplier may issue a statement of MISRA compliance, or collaborating "
            "organizations may agree common procedures and tools or exchange stub source; "
            "otherwise static or dynamic analysis of the binary can be used."
        ),
        "category": "process",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [26],
        "identifier_heavy": False,
        "answerable": True,
        "split": "heldout",
        "table": False,
    },
    {
        "question": (
            "What records must a supplier keep about the competence of its staff for MISRA "
            "compliance?"
        ),
        "ground_truth": (
            "Staff competence records that let an acquirer confirm the staff responsible for "
            "MISRA-related activities have the relevant skills and experience."
        ),
        "category": "process",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [28],
        "identifier_heavy": False,
        "answerable": True,
        "split": "heldout",
        "table": False,
    },
    {
        "question": (
            "What may happen to the compiler defect risk when aggressive optimization options "
            "are used, according to MISRA Compliance?"
        ),
        "ground_truth": (
            "More aggressive optimizations may increase the risk of exposing defects in the "
            "compiler, so optimization options should be reviewed and selected carefully."
        ),
        "category": "definition",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [14],
        "identifier_heavy": False,
        "answerable": True,
        "split": "dev",
        "table": False,
    },
    # ── Unanswerable: plausible questions whose answer is in no corpus document ──
    {
        "question": "How do you connect the Epson printer to a Wi-Fi network?",
        "ground_truth": (
            "Not in the corpus: the user guide documents only a USB connection and gives no "
            "wireless setup procedure."
        ),
        "category": "unanswerable",
        "gold_doc": "EpsonPrinterDocumentation.pdf",
        "gold_pages": [],
        "identifier_heavy": False,
        "answerable": False,
        "split": "heldout",
        "table": False,
    },
    {
        "question": "What is the print speed of the Epson printer in pages per minute?",
        "ground_truth": "Not in the corpus: no print speed figure is given.",
        "category": "unanswerable",
        "gold_doc": "EpsonPrinterDocumentation.pdf",
        "gold_pages": [],
        "identifier_heavy": True,
        "answerable": False,
        "split": "heldout",
        "table": True,
    },
    {
        "question": "What is the retail price of an Epson replacement ink bottle?",
        "ground_truth": "Not in the corpus: no prices are given.",
        "category": "unanswerable",
        "gold_doc": "EpsonPrinterDocumentation.pdf",
        "gold_pages": [],
        "identifier_heavy": False,
        "answerable": False,
        "split": "dev",
        "table": False,
    },
    {
        "question": "How many pages can one black ink bottle print?",
        "ground_truth": "Not in the corpus: the guide says yields vary but states no page yield.",
        "category": "unanswerable",
        "gold_doc": "EpsonPrinterDocumentation.pdf",
        "gold_pages": [],
        "identifier_heavy": False,
        "answerable": False,
        "split": "heldout",
        "table": False,
    },
    {
        "question": (
            "What is the maximum cyclomatic complexity value MISRA Compliance allows for a "
            "function?"
        ),
        "ground_truth": (
            "Not in the corpus: metric thresholds are left to the industry and organization; no "
            "limit is stated."
        ),
        "category": "unanswerable",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [],
        "identifier_heavy": True,
        "answerable": False,
        "split": "heldout",
        "table": False,
    },
    {
        "question": "What does MISRA C Rule 15.5 require about function exit points?",
        "ground_truth": (
            "Not in the corpus: MISRA Compliance 2020 does not reproduce the text of individual "
            "MISRA C rules."
        ),
        "category": "unanswerable",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [],
        "identifier_heavy": True,
        "answerable": False,
        "split": "dev",
        "table": False,
    },
    {
        "question": "Which ASIL level requires full MISRA compliance?",
        "ground_truth": "Not in the corpus: no ASIL levels are mapped to MISRA compliance.",
        "category": "unanswerable",
        "gold_doc": "MISRA-Compliance-2020.pdf",
        "gold_pages": [],
        "identifier_heavy": True,
        "answerable": False,
        "split": "heldout",
        "table": False,
    },
    {
        "question": "What is the FIT rate of the BTS7200-2EPA?",
        "ground_truth": "Not in the corpus: no failure-in-time or MTBF figure is published.",
        "category": "unanswerable",
        "gold_doc": "infineon-bts7200-2epa-datasheet-en.pdf",
        "gold_pages": [],
        "identifier_heavy": True,
        "answerable": False,
        "split": "heldout",
        "table": True,
    },
    {
        "question": "What is the unit price of the BTS7200-2EPA in quantities of 1000?",
        "ground_truth": "Not in the corpus: no pricing is given.",
        "category": "unanswerable",
        "gold_doc": "infineon-bts7200-2epa-datasheet-en.pdf",
        "gold_pages": [],
        "identifier_heavy": True,
        "answerable": False,
        "split": "dev",
        "table": False,
    },
    {
        "question": (
            "What SPI register address configures the overcurrent threshold of the BTS7200-2EPA?"
        ),
        "ground_truth": (
            "Not in the corpus: the device has no SPI interface or registers; thresholds are "
            "not register-configurable."
        ),
        "category": "unanswerable",
        "gold_doc": "infineon-bts7200-2epa-datasheet-en.pdf",
        "gold_pages": [],
        "identifier_heavy": True,
        "answerable": False,
        "split": "heldout",
        "table": False,
    },
    {
        "question": (
            "What is the sleep-mode current of the TCAN1042 when controlled through its INH pin?"
        ),
        "ground_truth": (
            "Not in the corpus: the TCAN1042 has Normal and Standby modes only and no INH pin."
        ),
        "category": "unanswerable",
        "gold_doc": "ti-tcan1042-q1-datasheet.pdf",
        "gold_pages": [],
        "identifier_heavy": True,
        "answerable": False,
        "split": "heldout",
        "table": True,
    },
    {
        "question": (
            "Which CAN identifiers can be configured for selective wake-up (partial networking) "
            "on the TCAN1042?"
        ),
        "ground_truth": "Not in the corpus: selective wake or partial networking is not described.",
        "category": "unanswerable",
        "gold_doc": "ti-tcan1042-q1-datasheet.pdf",
        "gold_pages": [],
        "identifier_heavy": True,
        "answerable": False,
        "split": "heldout",
        "table": False,
    },
    {
        "question": "What is the maximum CAN XL data rate supported by the TCAN1042?",
        "ground_truth": "Not in the corpus: CAN XL is not mentioned.",
        "category": "unanswerable",
        "gold_doc": "ti-tcan1042-q1-datasheet.pdf",
        "gold_pages": [],
        "identifier_heavy": True,
        "answerable": False,
        "split": "dev",
        "table": False,
    },
    {
        "question": (
            "What is the shutdown current of the TPS7B69 when its enable pin is pulled low?"
        ),
        "ground_truth": (
            "Not in the corpus: the TPS7B69xx-Q1 has no enable pin and no shutdown current is "
            "specified."
        ),
        "category": "unanswerable",
        "gold_doc": "ti-tps7b69-q1-datasheet.pdf",
        "gold_pages": [],
        "identifier_heavy": True,
        "answerable": False,
        "split": "heldout",
        "table": True,
    },
    {
        "question": "What is the power-good delay time of the TPS7B69 regulator?",
        "ground_truth": "Not in the corpus: the device has no power-good output.",
        "category": "unanswerable",
        "gold_doc": "ti-tps7b69-q1-datasheet.pdf",
        "gold_pages": [],
        "identifier_heavy": True,
        "answerable": False,
        "split": "heldout",
        "table": True,
    },
    {
        "question": "What is the output noise voltage of the TPS7B69 in microvolts RMS?",
        "ground_truth": "Not in the corpus: only PSRR is given; no output noise figure.",
        "category": "unanswerable",
        "gold_doc": "ti-tps7b69-q1-datasheet.pdf",
        "gold_pages": [],
        "identifier_heavy": True,
        "answerable": False,
        "split": "dev",
        "table": True,
    },
    {
        "question": "What is the update rate of the DAC on the STM32F103x8?",
        "ground_truth": (
            "Not in the corpus: the medium-density devices have no DAC; only high-density "
            "devices are noted as having one and no DAC characteristics are given."
        ),
        "category": "unanswerable",
        "gold_doc": "st-stm32f103c8-datasheet.pdf",
        "gold_pages": [],
        "identifier_heavy": True,
        "answerable": False,
        "split": "heldout",
        "table": False,
    },
    {
        "question": "What Ethernet MAC speed does the STM32F103xB support?",
        "ground_truth": "Not in the corpus: no Ethernet peripheral is described.",
        "category": "unanswerable",
        "gold_doc": "st-stm32f103c8-datasheet.pdf",
        "gold_pages": [],
        "identifier_heavy": True,
        "answerable": False,
        "split": "heldout",
        "table": False,
    },
    {
        "question": "Is the STM32F103 floating-point unit single or double precision?",
        "ground_truth": "Not in the corpus: no floating-point unit is mentioned.",
        "category": "unanswerable",
        "gold_doc": "st-stm32f103c8-datasheet.pdf",
        "gold_pages": [],
        "identifier_heavy": False,
        "answerable": False,
        "split": "dev",
        "table": False,
    },
    {
        "question": "What AES key lengths does the STM32F103 hardware crypto accelerator support?",
        "ground_truth": "Not in the corpus: no cryptographic accelerator is described.",
        "category": "unanswerable",
        "gold_doc": "st-stm32f103c8-datasheet.pdf",
        "gold_pages": [],
        "identifier_heavy": True,
        "answerable": False,
        "split": "heldout",
        "table": False,
    },
]
