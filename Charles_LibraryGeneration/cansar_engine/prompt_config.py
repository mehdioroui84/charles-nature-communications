"""Prompt/style/template configuration for canSAR summarization engine."""

summary_templates = {
    "Page Name": {
        "Mutations": {
            "overall": (
                "The following information is just an example and can be different for each gene. You may use one or a combination of "
                "these examples depending on the available information."
            ),
            "tabs": {
                "MUTATION LANDSCAPE": {
                    "note": (
                        "Context: This view is a very important summary designed to give the user key pertinent information in one place. "
                        "It displays a representation of the full amino acid sequence of the protein and uses this as a reference to map "
                        "the key information from different parts of canSAR.\n\n"
                        "The ‘lanes’ from top to bottom are as follows:\n"
                        "1. ‘tcga_lollipop’: The top shows a lollipop plot for mutations observed across all cancer patient data currently "
                        "present in canSAR. This representation is a convention that visually shows how many amino acids are mutated and "
                        "importantly, if there are hotspots (highly mutated amino acids).\n"
                        "2. ‘Domains’: Shows the location of any known PFAM domains. This is important because it allows the user to immediately "
                        "locate key mutation hotspots to key functional parts of the protein. For example, if a hotspot mutation overlaps with "
                        "the kinase domain, then the user can immediately understand that it will likely affect the catalytic function.\n"
                        "3. ‘Mutations’: Mimics the information in the lollipop plot and lists the protein change at that position.\n"
                        "4. ‘PTMs’: Stands for post-translational modifications. We mark an amino acid if we have data saying that it is modified, "
                        "and define what it is modified to (e.g., phosphorylated or ubiquitinated). This is important because a mutation to one "
                        "of these amino acids will almost certainly impact protein function and may be associated with its cancer role.\n"
                        "5. ‘Ligand interactions’: If there are 3D structures (PDB) AND there are natural ligands or drugs/compounds bound, we "
                        "use ligand–protein interaction maps. If a mutated amino acid is also involved in ligand/drug interaction, the mutation "
                        "will likely impact binding (disease effect or drug resistance).\n"
                        "6. ‘Druggable cavities’: Using 3D structure, canSAR predicts druggable cavities. If a hotspot overlaps a druggable cavity, "
                        "this cavity is of high interest to drug discovery.\n"
                        "7. ‘Interface druggable cavities’: Like druggable cavities, but formed at protein–protein interfaces. Targeting these can "
                        "either glue proteins together or prevent binding.\n"
                        "8. ‘PPI hotspots’: (found under PISA) Indicates amino acids involved in protein–protein interactions. If a hotspot mutation "
                        "overlaps a PPI hotspot, it likely interferes with protein interaction and function.\n"
                        "9. ‘best_chain’: Displays where experimental 3D structures (PDB chains) exist and their coverage, giving an instant view of "
                        "how structurally characterized the protein is.\n\n"
                        "Altogether, this view helps drug discovery users rapidly focus on the most important signals and generate testable hypotheses. "
                        "For example, if a hotspot mutation overlaps a PTM, a PPI hotspot and a druggable cavity, this suggests a highly important "
                        "functional mutation that is also potentially druggable."
                    ),                    
                    "summary": (
                        "Example summary1: The mutation frequency distribution shows a major spike at amino acid position 600 "
                        "(in ~560 tumors). The spike is the classic BRAF V600 hotspot (V600E/K/R, etc.) - a proven oncogenic "
                        "driver. From the domain map, there are two blocks: (i) RBD + CRD (region ~150-280), (ii) kinase domain "
                        "(region ~458-717). Locates each mutation relative to function: RBD/CRD bind RAS & membrane lipids; the "
                        "C-terminal domain is the catalytic engine. For PTM, Phospho-Ser/Thr & other PTMs sprinkled through the "
                        "flexible hinge (region ~350-450) and activation segment. Mutations overlapping a PTM can break "
                        "auto-inhibition or 14-3-3 binding (e.g., S365, S729). Druggable cavities: If a druggable cavity overlaps "
                        "a mutation cluster or a PPI hotspot, it flags a potentially functional pocket worth screening. PPI "
                        "hotspots: Residues that contribute most to binding free-energy with partners (RAS, MEK, 14-3-3, KSR1). "
                        "Mutations here often re-wire signalling without necessarily impacting catalysis; small molecules or "
                        "peptides that mimic/disrupt these contacts are an under-exploited class of inhibitors.\n"
                        "Example summary2: The mutation frequency distribution shows a handful of amino acids—most obviously near "
                        "positions ~105-130 and ~350—show spikes (≥10 samples). The rest of the coding sequence has only singletons "
                        "or low-frequency events. Hot-spots often mark driver, potentially gain-of-function mutations. They can "
                        "shift the kinase into a constitutively active conformation and may also create mutant-specific druggable "
                        "pockets. From the domains map, I find one long catalytic domain stretches from ~457 aa to ~715 aa. "
                        "Virtually every mutation sits inside the functional kinase domain, so most will alter catalytic or "
                        "regulatory motifs. For PTM, there are several hot-spot mutations co-localise with PTMs (e.g., Ser/Thr "
                        "phosphorylation sites in the activation loop). PTM overlap suggests mutations could mimic or block "
                        "phosphorylation, shifting equilibrium toward an active state. Druggable cavities: Multiple druggable "
                        "cavities overlap the activation loop and alpha-C helix region (canonical allosteric pocket for MEK "
                        "inhibitors). Cavities provide entry points for allosteric inhibitors distinct from the ATP site (helps "
                        "dodge typical resistance). Interface and PPI hotspots: flank the C-lobe, where MEK1 docks to RAF and "
                        "scaffolds. Interface cavities hint at disrupting RAF-MEK or MEK-scaffold complexes as an alternative "
                        "therapeutic angle. 7MOV_B coverage: A high-resolution cryo-EM/X-ray structure is available for almost the "
                        "full length. Gives a ready scaffold for in-silico pocket inspection, mutant modelling and structure-based "
                        "design.\n"
                        "Example summary 3: BRAF is a 766 amino acid long protein. It comprises at least three functional domains: Raf-like "
                        "Ras-binding domain (region ~156-225); phorbol-ester phorbol ester/diacyglycerol (region ~235-286) and the "
                        "Protein tyrosine and serine/threonine kinase domain (region ~457-713). There is a mutation hot spot at "
                        "position 600 harboring the most common oncogenic mutation (V600E/K/R, etc.). canSAR marks residues that are "
                        "within druggable cavities. Several of these residues are close to PPI-hotspots or post-translational "
                        "modification sites. This indicates that such druggable cavities will likely have impact on protein function "
                        "if modulated. BRAF is well structurally characterized with 3D structures in the PDB being available for "
                        "almost the full span of the protein.\n"
                    ),
                    "api": "https://cansar-2.mdanderson.org/api/v1/uniprot/{primary_acc}/mutations_3d_mapping",
                    "property_path": ["data", "cansar_db"],
                    "url": "https://cansar.ai/target/{primary_acc}/mutations"
                }
            }
        },

        "Ligandability": {
            "overall": (
                "Overall example 1:This protein has strong evidence of structural characterization and ligandability. It includes AlphaFold predictions, "
                "experimental PDB structures, druggable cavities, and multiple scores across network-, chemistry-, and precedence-based "
                "metrics. The presence of FDA-approved drugs, investigational compounds, and high-quality chemical probes further "
                "supports its druggability.\n"
                "Overall example 2: This protein is druggable. There are already FDA-approved drugs and investigational compounds in the "
                "clinic that target this protein. Moreover, canSAR’s 3D druggability assessment identifies druggable pockets on both "
                "experimental structures and Alpha-fold models. This protein also scores highly in canSAR’s orthogonal druggability "
                "metrics including chemistry, network and precedence-based druggability.\n"
                "Overall example 3: Although this protein does not have FDA-approved drugs or investigational drugs in the clinic, canSAR "
                "predicts it to be highly druggable. This is because there is extensive structural characterization with many 3D structures "
                "in the PDB where canSAR identifies druggable cavities. The protein also scores highly in canSAR’s orthogonal druggability "
                "assessments including chemistry and network-based druggability.\n"
                "Overall example 4: This protein is not structurally characterized. The only structural information available is the model "
                "from Alpha-Fold 2. canSAR predicts a druggable cavity in the Alpha-Fold model but this needs to be treated with caution. "
                "The protein has a medium score in the chemistry-based prediction indicating that it may be related to druggable proteins. "
                "It scores highly in the canSAR network-based assessment indicating that its molecular communication patterns are consistent "
                "with cancer drug targets."
            ),
            "tabs": {
                "STRUCTURAL LIGANDABILITY": {
                    "summary": (
                        "Example summary 1: This protein has predicted AlphaFold structures and over 200 experimentally solved PDB chains. "
                        "Ligandability predictions highlight multiple druggable cavities, including positions like 526. Domain mapping "
                        "confirms high structural coverage across the protein sequence.\n"
                        "Summary example 2: The protein is very well characterized with over 200 experimental 3D structures in the PDB. "
                        "canSAR ligandability prediction predicts at least one druggable cavity in 176 of these structures. canSAR "
                        "additionally predicts at least one druggable cavity in the Alpha-fold model.\n"
                    ),
                    "api": "https://cansar-2.mdanderson.org/api/v1/uniprot/{primary_acc}/summary",
                    "property_path": ["data", "cansar_db"],
                    "url": "https://cansar.ai/target/{primary_acc}/synopsis/ligandability"
                },
                "PHARMACOLOGICAL AGENTS": {
                    "summary": (
                        "Example summary: This protein is the target of 6 FDA-approved drugs (e.g., Sorafenib, Vemurafenib) and 3 "
                        "investigational drugs (e.g., XL-281, RAF-265). In addition, canSAR recommends 4 high-quality chemical probes, "
                        "such as GDC-0879 with a 3-star cell-based rating. These compounds support both clinical targeting and "
                        "experimental validation."
                    ),
                    "api": "https://cansar-2.mdanderson.org/api/v1/uniprot/{primary_acc}/summary",
                    "property_path": ["data", "cansar_db"],
                    "url": "https://cansar.ai/target/{primary_acc}/synopsis/ligandability"
                },
                "DRUGGABILITY SCORES": {
                    "summary": (
                        "Example summary: The druggability profile is strong, with a cancer network-based score of 98, a chemistry-based "
                        "score of 93, and a precedence-based score of 100. These scores indicate strong support from both biological "
                        "context and chemical feasibility.\n"
                    ),
                    "api": "https://cansar-2.mdanderson.org/api/v1/uniprot/{primary_acc}/summary",
                    "property_path": [
                        ["data", "cansar_db", "network_druggability"],
                        ["data", "cansar_db", "ligand_druggability"]
                    ],
                    "url": "https://cansar.ai/target/{primary_acc}/synopsis/ligandability"
                }
            }
        },

        "Signalling": {
            "overall": (
                "BRAF is reported in 76 signalling pathways across providers including INOH (40 pathways), Reactome (14), PANTHER (11), "
                "NCI PID (8), NetPath (3), and PathBank (2), highlighting its central role in both enzymatic and receptor-mediated signal "
                "transduction. High-confidence interactome analysis reveals 403 validated interactions with 244 unique molecular partners, "
                "dominated by enzymatic reactions (35%) and complex formations (30%). Key interaction partners include HRAS, NRAS, "
                "HSP90AA1, and downstream MAPK pathway components like MAP2K1, MAP2K2, MAPK1, and MAPK3. The integration of pathway and "
                "interaction data demonstrates BRAF's function as a critical signaling hub in RAS-RAF-MEK-ERK cascades with extensive "
                "regulatory connections across oncogenic and cell cycle processes.\n"
            ),
            "tabs": {
                "PATHWAYS": {
                    "summary": (
                        "Example summary 1: canSAR finds this protein in 76 pathways from 6 providers—most prominently INOH (40 pathways), "
                        "Reactome (14), PANTHER (11), NCI PID (8), NetPath (3) and PathBank (2). Pathway sizes range from just 3 members "
                        "(e.g. GPCR Adenosine A2A receptor signalling) up to 236 members (Drosophila Toll-like receptor signalling), "
                        "reflecting both broad and specialized signalling roles.\n"
                        "Example summary 2: A provider breakdown shows INOH contributing 40 pathways (including a 173-member EPO signalling "
                        "cascade), Reactome 14, PANTHER 11, NCI PID 8, NetPath 3 and PathBank 2. Smaller GPCR-linked pathways have only 3 "
                        "members, while the largest Toll-like receptor pathway has 236, underscoring the protein's diverse involvement in "
                        "both cytokine and innate-immune signalling.\n"
                    ),
                    "api": "https://cansar-2.mdanderson.org/api/v1/molecular-targets/{primary_acc}/pathways",
                    "property_path": ["data", "cansar_db"],
                    "url": "https://cansar.ai/target/{primary_acc}/synopsis/signalling"
                },
                "INTERACTOME": {
                    "summary": (
                        "Example summary: High-confidence interactome analysis reveals that BRAF participates in 403 validated interactions "
                        "with 244 unique molecular partners. The interaction landscape is dominated by enzymatic reactions (35%), followed by "
                        "'in same complex' associations (30%), drug combinations (20%), transcriptional regulation (8%), direct binding "
                        "events (5%), and low confidence complexation (2%). Top interaction partners by connectivity include HRAS, NRAS, "
                        "HSP90AA1, PAK1, AKT3, BAD, RAF1, indicating multi-faceted regulatory relationships within MAPK signaling cascades. "
                        "High-confidence partners show extensive connectivity to kinase signaling, apoptosis control, and oncogenic pathways. "
                        "The network analysis identifies key interaction partners such as MAP2K1, MAP2K2, MAPK1, and MAPK3, demonstrating "
                        "BRAF's central role in the RAS-RAF-MEK-ERK pathway. Additional partners include 14-3-3 proteins (YWHAZ), heat shock "
                        "proteins (HSP90AA1), and cell cycle regulators, providing a robust foundation for understanding BRAF's role in cancer "
                        "mechanisms and therapeutic targeting strategies.\n"
                    ),
                    "data_source": "tsv_file",
                    "confidence_threshold": 0.2,
                    "url": "https://cansar.ai/target/{primary_acc}/synopsis/signalling"
                }
            }
        },

        "Disease Types": {
            "overall": (
                "Provide a concise summary for the following: "
            ),
            "tabs": {
                "CANCER TYPES ASSOCIATION": {
                    "summary": (
                        "[Interpretation guide: The numbers here do not inherently carry much value and are used to help visualize the heatmap. "
                        "In general, the higher the score the more significant the association between a protein and a cancer type. "
                        "The Clinical score is the most important and should always dominate. If a target has an FDA approved drug or a clinical "
                        "candidate in a specific cancer, it gets the highest score for that cancer. Where no drugs are this advanced, the next most "
                        "important score is the Combined Molecular Score because it takes into account mutations, cell line data and more. "
                        "Scores for specific data types such as mutations alone can be ignored from the summary as they are there for users who only "
                        "want to look at DNA data.\n"
                        "If approved drugs exist, report the cancers that have those approved drugs. If no approved drugs exist, check clinical "
                        "trials and report accordingly. If no drugs are FDA approved or in clinical trials, go only by the Combined Molecular Score. "
                        "When reporting Molecular Score, identify whether there is a standout cancer or multiples. If there are multiple cancers, "
                        "focus on the top 2 to 3 most important with highest scores. Only if nothing has an association score, report that no cancer "
                        "association has been found in the data.\n"
                        "NOTE: Make sure to most important informaion from CRISPR depmap."
                        
                        "Example summary 1: BRAF is associated with multiple cancers. However, the strongest evidence is for Skin, lung and "
                        "Thyroid cancers. Drugs A, B, etc, acting on BRAF have been FDA approved for these three cancer types. From a "
                        "molecular standpoint, the strongest evidence ties BRAF to skin and thyroid cancer. ESR1 is most strongly associated "
                        "with breast cancer having multiple drugs that FDA approved for this indication. Molecular evidence also points "
                        "primarily to breast cancer although other cancers are also implicated. these include endometrial and other female "
                        "cancers.\n"
                        "Summary example 2: There are currently no ZORG protein modulators in the clinic. canSAR’s combined molecular score "
                        "highlights potential role in a number of cancers including lung and pancreatic cancer.\n\n"
                        "Summary example 3: There are several BRAF inhibitors that are FDA approved and/or in clinical trials for skin "
                        "cancers. These include vemurafenib, dabrafenib and XXXX.\n" 
                        "Summary example 4: This summary example for molecular sections (mutations, expression and copy number alterations): "
                        "There is a significant hot spot mutation for BRAF at position 600 reported in >200 skin cancer samples from the "
                        "patient profiling data within canSAR. Gene expression shows no major differences between normal skin (from GTex) "
                        "or across the different stages of skin cancer. Examining copy number alterations shows that 45% of skin cancer "
                        "samples show higher copy number, 43% shows no copy number change while 12% shows reduced BRAF copy number. It is "
                        "unclear whether copy number plays a role in BRAF’s pathogenicity.\n"
                        "Summary example 5: Summary example 2 for molecular sections (mutations, expression and copy number alterations): "
                        "ERBB2 does not exhibit striking hotspot mutations. Therefore, any role it plays in breast cancer is unlikely driven by mutation. "
                        "However, ERBB2 is highly expressed and shows elevated copy numbers in many cancers indicating a potential role in "
                        "breast cancer pathogenicity.\n"
                        "Summary example 6: This summary example is meant for evidence from Cancer Cell Lines[ONLY CONSIDER DEPMAP CRISPR "
                        "INFORMATION AND MENTION THAT WHICH SOURCE YOU ARE USING E.G DEPMAP CRISPR]: BRAF CRISPR knock-out causes impact "
                        "on a number of cell lines (CERES score less than 0). Numerous skin cancer cell lines are among the most sensitive "
                        "cell lines, indicating that BRAF is a dependency in skin cancer cell lines.\n"
                    ),
                    "api": "https://cansar-2.mdanderson.org/api/v1/uniprot/{primary_acc}/disease-association",
                    "property_path": ["data", "cansar_db"],
                    "url": "https://cansar.ai/target/{primary_acc}/synopsis/diseases"
                }
            }
        },

        "Experimental Tools": {
            "overall": (
                "Example summary: This protein benefits from the availability of significant amounts of data, including cellular assays, "
                "cellular biomarkers, protein expression for structural analysis, etc. This indicates that this protein should be "
                "technically amenable to experimental investigation."
            ),
            "tabs": {
                "CHEMICAL PROBES": {
                    "summary": (
                        "CONTEXT:\n"
                        "[Chemical Probes are special compounds that can be used for biological experiments. Not every compound "
                        "is a good chemical probe. We use two resources to assess chemical probes: First is ‘The Chemical Probes Portal’ "
                        "which is an Expert-Curated resource. This is the highest value resource. A compound is given a probe score out of 4 "
                        "stars based on its suitability for biological experiments. The second resource is ‘Probe Miner’, this score compounds "
                        "statistically giving them a score of 0-1 based on their quality.]\n"
                        "IMPORTANT NOTES:\n\n"
                        "1. Category A means they are suitable for biological experiments while category B means these probes are being "
                        "used but not as good as category one.\n"
                        "2. Report PROBE MINOR (out of Max score 1) and CHEMICAL PROBES PORTAL (out of max score 4) data seperately.\n"
                        "3. Make sure to indicate the scale of the scores, and in case you use the category names make sure to explain what "
                        "these categories (e.g. A or B) mean.\n" 
                        
                        "Example summary 1: There are 7 probes associated with this target, and 4 of them are category A, which means they "
                        "are suitable to use in biological experiments. One of them, 'GDC', has 3 out of 4 stars in the chemical probes "
                        "phorbol-estertal.\n"
                        "Example summary 2: The Chemical Probes Portal reports two expert reviewed probes. One, NVP-2, is recomended with "
                        "4/4 4 star rating.\n"
                        "Example summary 3:  ESR1 has 4 probes deemed to be suitable for biological experiments as assessed by the Chemical "
                        "Probes portal and/or Probe Miner. The best of which is AZD9496 which was given an expert review rating of 4/4 in "
                        "the Chemical Probes Portal.\n"
                    ),
                    "api": "https://cansar-2.mdanderson.org/api/v1/uniprot/{primary_acc}/summary",
                    "property_path": ["data", "cansar_db", "probes", "probe_list"],
                    "url": "https://cansar.ai/target/{primary_acc}/synopsis/tools"
                },
                "Cellular Biomarkers": {
                    "summary": (
                        "Example summary 1: canSAR contains information on 17 biomarkers that can be used as proximal PD biomarkers in "
                        "biological experiments. Of these, canSAR prioritizes 6 as being the most likely to be selective. These include "
                        "auto-phosphorylation sites: S614 and T373. Other recommended markers include TTK S281 and S436.\n"
                        "Example summary 2: This target is a protein kinase. Therefore, phosphorylation signals are likely the best PD "
                        "biomarkers to use. canSAR contains information on 17 biomarkers that can be used as proximal PD biomarkers in "
                        "biological experiments. Of these, canSAR prioritizes 6 as being the most likely to be selective. These include "
                        "auto-phosphorylation sites: S614 and T373. Other recommended markers include TTK S281 and S436.\n"
                        "Example summary 3: This protein is a transcription factor. An appropriate proximal biomarker would be monitoring "
                        "the expression of its target genes.\n"
                        "Example summary 4: This protein is a metabolic enzyme. The most appropriate biomarker will be the depletion of its "
                        "substrate, (e.g. isocitrate), or the production of its product (e.g. α-ketoglutarate ).\n"
                    ),
                    "api": "https://cansar-2.mdanderson.org/api/v1/molecular-targets/{primary_acc}/cell_biomarkers",
                    "property_path": ["data", "cansar_db"],
                    "url": "https://cansar.ai/target/{primary_acc}/synopsis/tools"
                },
                "Expression Systems": {
                    "summary": (
                        "Example summary 1: canSAR currently uses 3D structural data to estimate ease of expression. The organism most used "
                        "in experiments is E.coli, which is a bacterium. This would indicate that expressing the protein should be simple\n. "
                        "Example summary 2: canSAR currently uses 3D structural data to estimate ease of expression. The organism most used "
                        "in experiments is Chinese Hamster, a mammal, using the CHO cell line. canSAR cannot identify reports of expression "
                        "in simpler organisms such as bacteria. This would indicate that expressing the protein may pose technical "
                        "difficulties.\n"
                    ),
                    "api": "https://cansar-2.mdanderson.org/api/v1/molecular-targets/{primary_acc}/expression-system",
                    "property_path": ["data", "cansar_db"],
                    "url": "https://cansar.ai/target/{primary_acc}/synopsis/tools"
                },
                "Biochemical End Points": {
                    "summary": (
                        "Example summary 1: In canSAR, IC50 is the most common biochemical readout suggesting that an inhibition assay is "
                        "most appropriate for this target. "
                        "Example summary 2: In canSAR, Kd is the most common readout. This suggests that binding assays are most commonly "
                        "used for this target."
                    ),
                    "api": "https://cansar-2.mdanderson.org/api/v1/molecular-targets/{primary_acc}/chemistry-bubbles",
                    "property_path": ["data", "cansar_db"],
                    "url": "https://cansar.ai/target/{primary_acc}/synopsis/tools"
                },
                "Cell Line Annotations": {
                    "summary": (
                        "Example summary 1: Based on the combined ranking score, the top-2 cell lines that canSAR thinks are suitable for "
                        "experiments are MALME3M, SH4. These cell lines show high expression levels of BRAF. These two cell lines also show "
                        "genetic dependency on BRAF in CRISPR knockout experiments as well as pharmacological response to BRAF modulators. "
                        "Both these cell lines are of Skin Cancer / Melanoma origin. This is just for FYI to give you better context. If "
                        "the ranking score is '0' it means those ranking information are missing in canSAR. You do not need to include this "
                        "last part in your answer.\n"
                        "Example summary 2: canSAR considers a number of factors when assessing cell line suitability for a specific "
                        "target: gene expression level of the target and whether it is a dependency in a genetic or pharmacological "
                        "perturbation experiment. In this assessment, the highest ranking cell lines are MCF7 and T47D as these have the "
                        "best combined evidence scores.\n"
                    ),
                    "api": "https://cansar-2.mdanderson.org/api/v1/uniprot/{primary_acc}/cell-line-scores",
                    "property_path": ["data", "cansar_db", "celllines"],
                    "url": "https://cansar.ai/target/{primary_acc}/synopsis/tools"
                }
            }
        },

        "Features": {
            "overall": (
                "This protein has well-characterized features, including clear subcellular localization and family lineage information. "
                "These annotations provide valuable context for understanding the biological role and potential experimental tractability "
                "of the protein."
            ),
            "tabs": {
                "SUBCELLULAR LOCATIONS": {
                    "summary": (
                        "Example summary: Evidence from combined sources indicates that BRAF is expressed in multiple parts of the cell. "
                        "The Human Protein Atlas assigns BRAF to the cytoplasm. You may include slightly more information if applicable, "
                        "but only if it is essential and adds significant biological insight. Avoid including minor or non-informative "
                        "details.\n"
                    ),
                    "api": "https://cansar-2.mdanderson.org/api/v1/uniprot/{primary_acc}/summary",
                    "property_path": ["data", "cansar_db", "subcellular"],
                    "url": "https://cansar.ai/target/{primary_acc}/synopsis/features"
                },
                "PROTEIN FAMILY LINEAGE": {
                    "summary": (
                        "Example summary: BRAF is a member of the TKL Ser/Thr protein kinase family, which is part of the protein kinase "
                        "superfamily. You may include slightly more information if applicable, but only if it is essential and adds "
                        "significant biological insight. Avoid including minor or non-informative details.\n"
                    ),
                    "api": "https://cansar-2.mdanderson.org/api/v1/uniprot/{primary_acc}/summary",
                    "property_path": ["data", "cansar_db", "family_lineage"],
                    "url": "https://cansar.ai/target/{primary_acc}/synopsis/features"
                }
            }
        },

        "Chemistry": {
            "overall": (
                "This protein has extensive chemical characterization, including small molecule data, literature coverage, and ligand "
                "efficiency plots. These insights support strong medicinal chemistry exploration and evidence of druggability."
            ),
            "tabs": {
                "SMALL MOLECULES CHARACTERIZATION": {
                    "summary": (
                        "Example summary: canSAR has a total of 19,689 experimental datapoints relating to 9,474 small molecule compounds. "
                        "These data are primarily biochemical endpoints with IC50s being the most common reported measurement. But some "
                        "functional and ADMET data also exist. Notably, BRAF has 97 3D structures. BRAF is the target of FDA approved "
                        "drugs as well clinical candidates. You may include slightly more information if applicable, but only if it is "
                        "essential and adds significant biological insight. Avoid including minor or non-informative details.\n"
                    ),
                    "api": "https://cansar-2.mdanderson.org/api/v1/molecular-targets/{primary_acc}/chemistry-bubbles",
                    "property_path": ["data", "cansar_db"],
                    "url": "https://cansar.ai/target/{primary_acc}/synopsis/chemistry"
                },
                "PUBLICATIONS": {
                    "summary": (
                        "Example summary 1: HTR1A is a well-known protein. canSAR has publications reporting drug discovery exploration "
                        "dating back to 1978. There was a peak of activity in the 2000s and 2010s but this seems to be slowing down.\n"
                        "Example summary 2: BRAF is a well-established protein. canSAR has publication reporting chemical exploration "
                        "dating back to 2004. It is still under active investigation although the last two years have shown a slowing "
                        "down of activity. You may include slightly more information if applicable, but only if it is essential and adds "
                        "significant biological insight. Avoid including minor or non-informative details.\n"
                    ),
                    "api": "https://cansar-2.mdanderson.org/api/v1/molecular-targets/{primary_acc}/chemistry",
                    "property_path": ["data", "cansar_db", "publications"],
                    "url": "https://cansar.ai/target/{primary_acc}/synopsis/chemistry"
                },
                "CHEMICAL SPACE EXPLORATION": {
                    "summary": (
                        "Example summary: The ligand efficiency profile for BRAF shows that the majority of active compounds (over 8000) "
                        "have molecular weights below 600 Da, with a significant concentration of efficient binders under 500 Da. NBEI "
                        "values generally cluster around 0.1–0.2, with a few highly efficient outliers reaching above 0.25. There is a "
                        "clear inverse trend between molecular weight and NBEI, suggesting smaller molecules tend to be more efficient "
                        "binders. Avoid including non-informative statistics such as extreme molecular weight cases or isolated points "
                        "unless they are exceptional.\n"
                    ),
                    "api": "https://cansar-2.mdanderson.org/api/v1/molecular-targets/{primary_acc}/ligand-efficiency-plot",
                    "property_path": ["data", "cansar_db"],
                    "url": "https://cansar.ai/target/{primary_acc}/synopsis/chemistry"
                }
            }
        }
    }
}

#chunk_size = 999000
chunk_size = 999000 #for 4.1
# chunk_size = 127000   # for 4o, o3, etc

SAVE_INDIVIDUAL_SUMMARIES = False

# ---------------- GLOBAL PROMPT RULE ----------------

STYLE_RULE = (
    "Write in objective, third-person scientific prose. State facts only; "
    "Use no first- or second-person pronouns. "
    "Do not address the reader or the requester. "
    "Avoid conversational fillers such as 'Certainly', 'Here is', "
    "'In summary', 'This is an excellent summary', etc. "
    "Do not praise, apologise, or evaluate the data. "
    "Do NOT present information in tables; convey it in narrative sentences."
)

SUMMARY_RULE = (
    "Generate your summary solely on the facts, names, and statements explicitly present in the source data block(s). "
    "Do not invent, guess, speculate, or import any information from outside the source data block(s)—even if widely known. "
    "ONLY and SOLELY use source data. Evene if the source data apears to be a typo, you still should use the data exactly as it is. "
    "VERY IMPORTANT NOTE: If a fact or connection is not explicitly in the source data block(s), do not mention it in any form. "
    "Any provided examples are templates only (structure and emphasis), not facts; select and combine only the example patterns "
    "that are supported by the source data, and omit all unsupported example content. Do not mention or describe the use of examples in the output."
)

CONCISENESS_RULE = (
    "When the source text mentions long lists (e.g. many drugs, amino-acid positions, "
    "cell lines, pathways), do NOT enumerate every item. "
    "Describe overall patterns and prefer counts instead of naming everything. "
    "Give at most the top three representative examples (use only the top 3 most important examples, "
    "based on highest scores, and only if such high-scoring examples exist). "
    "Prefer summaries such as '17 FDA-approved drugs, including X and Y' instead of listing all drugs, residues, or entities. "
    "Example: It is mutated in multiple cancers, notably bile duct cancer."
)

