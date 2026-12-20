"""Domain-specific deterministic per-molecule SMARTS structural alerts and physicochemical rules.

Zero corpus-level statistics: every feature is computed independently from a single SMILES.
Covers:
  - dili: Drug-Induced Liver Injury (reactive metabolite / hepatotoxicity alerts + Rule-of-Two)
  - pgp: P-glycoprotein inhibition (Rule-of-4 + amphiphilic basic/aromatic pharmacophores)
  - bbb: Blood-Brain Barrier penetration (Pfizer CNS MPO + Clark/Kelder rules + exclusion alerts)
  - cyp3a4s: CYP3A4 substrate recognition (active-site binding + metabolic soft-spot SMARTS)
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, QED, rdMolDescriptors

# ---------------------------------------------------------------------------
# 1. DILI (Drug-Induced Liver Injury) reactive-metabolite & hepatotox SMARTS
#    Sources: Stepan et al., Hewitt et al., Liu et al., Greene et al. DILI alerts
# ---------------------------------------------------------------------------
_DILI_SMARTS_RAW: List[Tuple[str, str]] = [
    ("aniline", "[c][NX3;H2,H1;!$(NC=O)]"),
    ("acetanilide", "c[NH]C(=O)[CH3,CH2]"),
    ("nitro_arom", "[c][$([NX3](=O)=O),$([NX3+](=O)[O-])]"),
    ("nitro_aliph", "[C][$([NX3](=O)=O),$([NX3+](=O)[O-])]"),
    ("hydrazine_hydrazide", "[NX3][NX3]"),
    ("furan", "c1ccoc1"),
    ("thiophene", "c1ccsc1"),
    ("pyrrole", "c1cc[nH]c1"),
    ("thiazole", "c1cscn1"),
    ("thiazolidinedione", "O=C1CSC(=O)N1"),
    ("catechol", "c1ccc(O)c(O)c1"),
    ("hydroquinone", "c1cc(O)ccc1O"),
    ("aminophenol", "c1cc([NX3;H2,H1])ccc1[OH]"),
    ("ortho_aminophenol", "c1ccc([NX3;H2,H1])c([OH])c1"),
    ("quinone", "O=C1C=CC(=O)C=C1"),
    ("michael_acceptor", "[#6]=[#6]-[C,S,N](=[O,S])"),
    ("epoxide_aziridine", "[O,N]1CC1"),
    ("acyl_glucuronide_acid", "[CX3](=O)[OX2H1,O-]"),
    ("aryl_acetic_acid", "c[CH2,CH1]C(=O)[OH,O-]"),
    ("thiourea_thioamide", "[NX3][CX3](=[SX1])[NX3,#6]"),
    ("thiol_disulfide", "[SX2H1,SX2][SX2]"),
    ("sulfonamide", "[SX4](=O)(=O)[NX3]"),
    ("aryl_sulfonamide", "c[SX4](=O)(=O)[NX3]"),
    ("alkyl_halide", "[CX4][Cl,Br,I]"),
    ("polyhalogenated_arom", "c([F,Cl,Br,I])c([F,Cl,Br,I])"),
    ("aryl_chloride", "c[Cl]"),
    ("aryl_bromide_iodide", "c[Br,I]"),
    ("trifluoromethyl", "[CX4](F)(F)F"),
    ("cyclopropylamine", "[NX3]C1CC1"),
    ("terminal_alkyne", "[CX2]#[CH1]"),
    ("internal_alkyne", "[CX2]#[CX2]"),
    ("beta_lactam", "O=C1CCN1"),
    ("tricyclic_core", "c1ccc2c(c1)[#6,#7,#8,#16]c3ccccc3[#6,#7,#8,#16]2"),
    ("steroid_core", "C1CCC2C(C1)CCC3C2CCC4CCCCC34"),
    ("indole", "c1ccc2[nH]ccc2c1"),
    ("methylenedioxyphenyl", "c1ccc2OCOc2c1"),
    ("urea", "[NX3]C(=O)[NX3]"),
    ("carbamate", "[NX3]C(=O)O[#6]"),
    ("imidazoline_imidazole", "c1c[nH]cn1"),
    ("triazole", "c1nnc[nH]1"),
    ("pyridine", "c1ccncc1"),
    ("pyrimidine", "c1cncnc1"),
    ("piperazine", "C1CNCCN1"),
    ("phenol", "c[OH]"),
    ("tertiary_amine", "[NX3;H0;!$(NC=O);!$(NS=O)]([#6])([#6])[#6]"),
    ("quaternary_n", "[NX4+]"),
    ("ester", "[#6]C(=O)O[#6]"),
    ("amide", "[#6]C(=O)[NX3]"),
    ("nitrile", "[CX2]#[NX1]"),
    ("sulfoxide_sulfone", "[#16X3,#16X4](=O)"),
    ("phosphate_phosphonate", "[PX4](=O)([O,N])([O,N])"),
]

# ---------------------------------------------------------------------------
# 2. Pgp_Broccatelli (P-gp inhibitor pharmacophores & scaffolds)
# ---------------------------------------------------------------------------
_PGP_SMARTS_RAW: List[Tuple[str, str]] = [
    ("basic_tertiary_amine", "[NX3;H0;!$(NC=O);!$(NS=O);!$(Nc)]([CX4])([CX4])[CX4]"),
    ("basic_secondary_amine", "[NX3;H1;!$(NC=O);!$(NS=O);!$(Nc)]([CX4])[CX4]"),
    ("basic_primary_amine", "[NX3;H2;!$(NC=O);!$(NS=O);!$(Nc)][CX4]"),
    ("piperazine", "C1CNCCN1"),
    ("piperidine", "C1CCNCC1"),
    ("morpholine", "C1COCCN1"),
    ("pyrrolidine", "C1CCNC1"),
    ("guanidine_amidine", "[NX3][CX3](=[NX2])[NX3,#6]"),
    ("pyridine", "c1ccncc1"),
    ("quinoline_isoquinoline", "c1ccc2ncccc2c1"),
    ("diphenylmethyl", "c1ccccc1[CH,C,N]c2ccccc2"),
    ("biphenyl", "c1ccccc1-c2ccccc2"),
    ("tricyclic", "c1ccc2c(c1)[#6,#7,#8,#16]c3ccccc3[#6,#7,#8,#16]2"),
    ("steroid", "C1CCC2C(C1)CCC3C2CCC4CCCCC34"),
    ("macrocycle_12plus", "[r12,r13,r14,r15,r16,r17,r18,r19,r20]"),
    ("dihydropyridine", "C1=CC(C=CN1)"),
    ("methoxy_aryl", "cO[CH3]"),
    ("dimethoxy_aryl", "c(O[CH3])c(O[CH3])"),
    ("aryl_ether", "cO[#6]"),
    ("carboxylic_acid", "[CX3](=O)[OX2H1,O-]"),
    ("sulfonamide", "[SX4](=O)(=O)[NX3]"),
    ("amide", "[#6]C(=O)[NX3]"),
    ("ester", "[#6]C(=O)O[#6]"),
    ("urea", "[NX3]C(=O)[NX3]"),
    ("carbamate", "[NX3]C(=O)O[#6]"),
    ("aryl_halogen", "c[F,Cl,Br,I]"),
    ("trifluoromethyl", "[CX4](F)(F)F"),
    ("phenol", "c[OH]"),
    ("aliphatic_oh", "[CX4][OH]"),
    ("ketone", "[#6]C(=O)[#6]"),
    ("nitrile", "[CX2]#[NX1]"),
    ("indole", "c1ccc2[nH]ccc2c1"),
    ("benzimidazole", "c1ccc2[nH]cnc2c1"),
    ("imidazole", "c1c[nH]cn1"),
    ("quaternary_n", "[NX4+]"),
    ("nitro", "[$([NX3](=O)=O),$([NX3+](=O)[O-])]"),
    ("phosphate", "[PX4](=O)"),
    ("sugar_ring", "C1OC(CO)C(O)C(O)C1O"),
]

# ---------------------------------------------------------------------------
# 3. BBB_Martins (Blood-Brain Barrier CNS MPO + exclusion/penetration motifs)
# ---------------------------------------------------------------------------
_BBB_SMARTS_RAW: List[Tuple[str, str]] = [
    ("carboxylic_acid", "[CX3](=O)[OX2H1,O-]"),
    ("sulfonic_acid", "[SX4](=O)(=O)[OX2H1,O-]"),
    ("phosphoric_acid", "[PX4](=O)([OX2H1,O-])"),
    ("quaternary_n", "[NX4+]"),
    ("zwitterion_acid_amine", "[CX3](=O)[OX2H1,O-]"),
    ("guanidine", "[NX3]C(=[NX2])[NX3]"),
    ("amidine", "[#6]C(=[NX2])[NX3]"),
    ("sugar_pyranose", "[C]1[O][C]([C][O])[C]([O])[C]([O])[C]1"),
    ("polyol_vicinal", "[CX4]([OH])[CX4]([OH])"),
    ("peptide_bond", "[NX3;H1]C(=O)[CH1]([NX3])"),
    ("beta_lactam", "O=C1CCN1"),
    ("basic_tertiary_amine", "[NX3;H0;!$(NC=O);!$(NS=O);!$(Nc)]([CX4])([CX4])[CX4]"),
    ("basic_secondary_amine", "[NX3;H1;!$(NC=O);!$(NS=O);!$(Nc)]([CX4])[CX4]"),
    ("basic_primary_amine", "[NX3;H2;!$(NC=O);!$(NS=O);!$(Nc)][CX4]"),
    ("piperazine", "C1CNCCN1"),
    ("piperidine", "C1CCNCC1"),
    ("morpholine", "C1COCCN1"),
    ("pyrrolidine", "C1CCNC1"),
    ("benzodiazepine", "c1ccc2c(c1)C(=NCC(=O)N2)"),
    ("tricyclic_cns", "c1ccc2c(c1)[#6,#7,#8,#16]c3ccccc3[#6,#7,#8,#16]2"),
    ("phenethylamine", "c1ccccc1CC[NX3]"),
    ("tryptamine_indole", "c1ccc2[nH]ccc2c1"),
    ("barbiturate", "O=C1NC(=O)NC(=O)C1"),
    ("steroid", "C1CCC2C(C1)CCC3C2CCC4CCCCC34"),
    ("aryl_fluorine", "cF"),
    ("aryl_chlorine", "cCl"),
    ("trifluoromethyl", "[CX4](F)(F)F"),
    ("sulfonamide", "[SX4](=O)(=O)[NX3]"),
    ("urea", "[NX3]C(=O)[NX3]"),
    ("amide", "[#6]C(=O)[NX3]"),
    ("ester", "[#6]C(=O)O[#6]"),
    ("ether", "[#6]O[#6]"),
    ("phenol", "c[OH]"),
    ("aliphatic_oh", "[CX4][OH]"),
    ("nitro", "[$([NX3](=O)=O),$([NX3+](=O)[O-])]"),
    ("macrocycle", "[r12,r13,r14,r15,r16,r17,r18,r19,r20]"),
]

# ---------------------------------------------------------------------------
# 4. CYP3A4_Substrate_CarbonMangels (metabolic soft spots + active-site motifs)
# ---------------------------------------------------------------------------
_CYP3A4S_SMARTS_RAW: List[Tuple[str, str]] = [
    ("n_methyl_amine", "[NX3;!$(NC=O);!$(NS=O)][CH3]"),
    ("n_alkyl_tertiary", "[NX3;H0;!$(NC=O);!$(NS=O)]([CX4])([CX4])[CX4]"),
    ("o_methyl_aryl", "cO[CH3]"),
    ("o_alkyl_ether", "[CX4]O[CX4]"),
    ("benzylic_ch", "c[CH3,CH2,CH1]"),
    ("allylic_ch", "[CX3]=[CX3][CH3,CH2,CH1]"),
    ("alpha_hetero_ch", "[NX3,OX2,SX2][CH2,CH1][#6]"),
    ("s_oxidation_thioether", "[#6][SX2][#6]"),
    ("steroid_core", "C1CCC2C(C1)CCC3C2CCC4CCCCC34"),
    ("macrocycle", "[r12,r13,r14,r15,r16,r17,r18,r19,r20]"),
    ("dihydropyridine", "C1=CC(C=CN1)"),
    ("benzodiazepine", "c1ccc2c(c1)C(=NCC(=O)N2)"),
    ("imidazole", "c1c[nH]cn1"),
    ("triazole", "c1nnc[nH]1"),
    ("pyridine", "c1ccncc1"),
    ("piperazine", "C1CNCCN1"),
    ("piperidine", "C1CCNCC1"),
    ("indole", "c1ccc2[nH]ccc2c1"),
    ("tricyclic", "c1ccc2c(c1)[#6,#7,#8,#16]c3ccccc3[#6,#7,#8,#16]2"),
    ("amide", "[#6]C(=O)[NX3]"),
    ("ester", "[#6]C(=O)O[#6]"),
    ("carbamate", "[NX3]C(=O)O[#6]"),
    ("urea", "[NX3]C(=O)[NX3]"),
    ("sulfonamide", "[SX4](=O)(=O)[NX3]"),
    ("carboxylic_acid", "[CX3](=O)[OX2H1,O-]"),
    ("phenol", "c[OH]"),
    ("aliphatic_oh", "[CX4][OH]"),
    ("ketone", "[#6]C(=O)[#6]"),
    ("aryl_halogen", "c[F,Cl,Br,I]"),
    ("trifluoromethyl", "[CX4](F)(F)F"),
    ("furan", "c1ccoc1"),
    ("thiophene", "c1ccsc1"),
    ("methylenedioxyphenyl", "c1ccc2OCOc2c1"),
    ("alkyne", "[CX2]#[CX2,CH1]"),
    ("quaternary_n", "[NX4+]"),
    ("nitro", "[$([NX3](=O)=O),$([NX3+](=O)[O-])]"),
]


def _compile(raw: List[Tuple[str, str]]) -> List[Tuple[str, Chem.Mol]]:
    out = []
    for name, sm in raw:
        p = Chem.MolFromSmarts(sm)
        if p is not None:
            out.append((name, p))
    return out


_COMPILED: Dict[str, List[Tuple[str, Chem.Mol]]] = {
    "dili": _compile(_DILI_SMARTS_RAW),
    "pgp": _compile(_PGP_SMARTS_RAW),
    "bbb": _compile(_BBB_SMARTS_RAW),
    "cyp3a4s": _compile(_CYP3A4S_SMARTS_RAW),
}


def _cns_mpo_score(mw: float, logp: float, tpsa: float, hbd: float, basic_n: float) -> Tuple[float, List[float]]:
    """Pfizer CNS MPO (Wager et al. 2010) 6-component desirability score (0..6)."""
    # Desirability ramps (linear interpolation between optimal and upper/lower bounds)
    def _ramp_down(val: float, low: float, high: float) -> float:
        if val <= low:
            return 1.0
        if val >= high:
            return 0.0
        return (high - val) / (high - low)

    def _ramp_tpsa(val: float) -> float:
        if 40.0 <= val <= 90.0:
            return 1.0
        if val < 40.0:
            return max(0.0, (val - 20.0) / 20.0)
        return max(0.0, (120.0 - val) / 30.0)

    d_logp = _ramp_down(logp, 3.0, 5.0)
    # Approximate LogD7.4 shift for basic amines / acids
    d_logd = _ramp_down(logp - 0.5 * min(basic_n, 2.0), 2.0, 4.0)
    d_mw = _ramp_down(mw, 360.0, 500.0)
    d_tpsa = _ramp_tpsa(tpsa)
    d_hbd = _ramp_down(hbd, 0.5, 3.5)
    d_pka = 1.0 if basic_n == 0 else (0.7 if basic_n == 1 else 0.2)
    comps = [d_logp, d_logd, d_mw, d_tpsa, d_hbd, d_pka]
    return float(sum(comps)), comps


def compute_domain_alerts(mol: Chem.Mol | None, neutral_mol: Chem.Mol | None, domain: str) -> np.ndarray:
    """Compute domain-specific SMARTS counts, binary flags, and physicochemical rules."""
    patterns = _COMPILED[domain]
    n_pat = len(patterns)
    # Extra rule/ratio features: 18 domain-specific scalar features
    n_extra = 18
    total_len = n_pat * 2 + n_extra

    m = neutral_mol if neutral_mol is not None else mol
    if m is None:
        return np.zeros(total_len, dtype=np.float32)

    counts = np.zeros(n_pat, dtype=np.float32)
    flags = np.zeros(n_pat, dtype=np.float32)
    for i, (_, pat) in enumerate(patterns):
        matches = m.GetSubstructMatches(pat)
        c = len(matches)
        counts[i] = float(c)
        flags[i] = 1.0 if c > 0 else 0.0

    mw = float(Descriptors.MolWt(m))
    logp = float(Descriptors.MolLogP(m))
    tpsa = float(Descriptors.TPSA(m))
    asa = float(Descriptors.LabuteASA(m)) + 1e-6
    hbd = float(Descriptors.NumHDonors(m))
    hba = float(Descriptors.NumHAcceptors(m))
    rot = float(Descriptors.NumRotatableBonds(m))
    fsp3 = float(Descriptors.FractionCSP3(m))
    heavy = float(max(m.GetNumHeavyAtoms(), 1))
    n_arom_rings = float(rdMolDescriptors.CalcNumAromaticRings(m))
    n_rings = float(rdMolDescriptors.CalcNumRings(m))
    n_hetero = float(Descriptors.NumHeteroatoms(m))
    n_no = float(sum(1 for a in m.GetAtoms() if a.GetAtomicNum() in (7, 8)))
    n_hal = float(sum(1 for a in m.GetAtoms() if a.GetAtomicNum() in (9, 17, 35, 53)))
    formal_chg = float(Chem.GetFormalCharge(mol)) if mol is not None else 0.0
    abs_chg = float(sum(abs(a.GetFormalCharge()) for a in mol.GetAtoms())) if mol is not None else 0.0
    qed_val = float(QED.qed(m)) if heavy > 1 else 0.0

    # Domain-tailored physicochemical rules
    if domain == "dili":
        # Chen et al. Rule-of-Two (MW >= 400 and LogP >= 3) + reactive alert density
        ro2 = 1.0 if (mw >= 400.0 and logp >= 3.0) else 0.0
        ro2_soft = max(0.0, (mw - 300.0) / 200.0) * max(0.0, (logp - 1.5) / 3.0)
        tot_alerts = float(flags.sum())
        tot_cnt = float(counts.sum())
        extra = [
            ro2, ro2_soft, tot_alerts, tot_cnt, tot_cnt / heavy,
            tpsa / asa, tpsa / max(mw, 1.0), logp / max(tpsa, 1.0),
            n_arom_rings / max(n_rings, 1.0), n_hal / heavy, n_hetero / heavy,
            n_no, hbd + hba, formal_chg, abs_chg, qed_val,
            1.0 if (mw > 500.0 or logp > 5.0) else 0.0,
            math.log1p(max(mw, 0.0)) * max(logp, 0.0),
        ]
    elif domain == "pgp":
        # Didziapetris / Broccatelli Rule-of-4: MW >= 400, N+O >= 8, basic N
        rule4_mw = 1.0 if mw >= 400.0 else 0.0
        rule4_no = 1.0 if n_no >= 8.0 else 0.0
        rule4_both = 1.0 if (mw >= 400.0 and n_no >= 8.0) else 0.0
        basic_n = float(counts[0] + counts[1] + counts[2])
        tot_alerts = float(flags.sum())
        extra = [
            rule4_mw, rule4_no, rule4_both, basic_n, tot_alerts,
            n_no, tpsa / asa, logp - 0.1 * tpsa,
            mw * max(logp, 0.0) / 1000.0, hba / heavy, hbd / heavy,
            n_arom_rings, n_rings, rot / heavy, fsp3,
            formal_chg, abs_chg, qed_val,
        ]
    elif domain == "bbb":
        basic_n = float(counts[11] + counts[12] + counts[13])
        mpo, comps = _cns_mpo_score(mw, logp, tpsa, hbd, basic_n)
        # Clark / Kelder BBB penetration rules
        clark_tpsa = 1.0 if tpsa < 90.0 else 0.0
        kelder_tpsa = 1.0 if tpsa < 60.0 else 0.0
        clark_no = 1.0 if n_no <= 5.0 else 0.0
        clark_logp_no = logp - n_no
        clark_pass = 1.0 if (tpsa < 90.0 and mw < 450.0 and hbd <= 3.0 and n_no <= 5.0) else 0.0
        excl_alerts = float(flags[:11].sum())
        extra = [
            mpo, comps[0], comps[1], comps[2], comps[3], comps[4],
            clark_tpsa, kelder_tpsa, clark_no, clark_logp_no, clark_pass,
            excl_alerts, tpsa / asa, (hbd + hba) / heavy,
            n_no, formal_chg, abs_chg, qed_val,
        ]
    else:  # cyp3a4s
        soft_spots = float(counts[:8].sum())
        soft_flags = float(flags[:8].sum())
        large_lipo = 1.0 if (mw >= 350.0 and logp >= 2.0) else 0.0
        extra = [
            soft_spots, soft_flags, soft_spots / heavy, large_lipo,
            mw / 500.0, logp, tpsa / asa, rot / heavy,
            fsp3, n_arom_rings, n_rings, n_no,
            hba, hbd, n_hal / heavy, formal_chg, abs_chg, qed_val,
        ]

    return np.concatenate([counts, flags, np.array(extra, dtype=np.float32)]).astype(np.float32)
