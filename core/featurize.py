"""Strictly per-molecule deterministic featurization for TDC ADMET benchmarks.

Zero corpus-level statistics: every molecule is featurized independently from its
SMILES string alone, guaranteeing zero train/test leakage.

Pretrained backbones (STRICTLY ZERO BIOASSAY SUPERVISION):
  - ibm/MoLFormer-XL-both-10pct (unlabeled ZINC + PubChem SMILES MLM)
  - DeepChem/ChemBERTa-77M-MTR (PubChem 77M deterministic RDKit physicochemical regression)
  - DeepChem/ChemBERTa-77M-MLM (PubChem 77M SMILES MLM)
  - CheMeleon Foundation D-MPNN (PubChem 1M Mordred descriptors, Zenodo 15426600)
  - snap-stanford/pretrain-gnns ZINC15 2M purely self-supervised GINs
    (contextpred, masking, edgepred, infomax)
"""

from __future__ import annotations

import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Avalon import pyAvalonTools
from rdkit.Chem import (
    Descriptors,
    MACCSkeys,
    rdFingerprintGenerator,
    rdReducedGraphs,
)
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Pharm2D import Generate as Pharm2DGenerate
from rdkit.Chem.Pharm2D import Gobbi_Pharm2D

from domain_alerts import compute_domain_alerts

RDLogger.DisableLog("rdApp.*")

SUITE_DIR = Path(__file__).resolve().parent.parent
HERG_DIR = SUITE_DIR.parent / "tdc-herg"
WEIGHTS_DIR = HERG_DIR / "weights"

if str(HERG_DIR) not in sys.path:
    sys.path.insert(0, str(HERG_DIR))

_MORGAN_R1 = rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=1024)
_MORGAN_R2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_MORGAN_R3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
_FMORGAN_R2 = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=1024,
    atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
)
_RDKIT_FP = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048)
_ATOM_PAIR = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=1024)
_TOP_TORSION = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=1024)

_DESC_FUNCS = [fn for _, fn in Descriptors._descList]
_LARGEST_FRAG = rdMolStandardize.LargestFragmentChooser()
_UNCHARGER = rdMolStandardize.Uncharger()

_NEUTRAL_DESC_FUNCS = [
    Descriptors.MolWt,
    Descriptors.MolLogP,
    Descriptors.MolMR,
    Descriptors.TPSA,
    Descriptors.LabuteASA,
    Descriptors.FractionCSP3,
    Descriptors.HeavyAtomCount,
    Descriptors.NumHAcceptors,
    Descriptors.NumHDonors,
    Descriptors.NumHeteroatoms,
    Descriptors.NumRotatableBonds,
    Descriptors.NumAromaticRings,
    Descriptors.NumAliphaticRings,
    Descriptors.NumSaturatedRings,
    Descriptors.NumAromaticHeterocycles,
    Descriptors.NumAromaticCarbocycles,
    Descriptors.RingCount,
    Descriptors.BertzCT,
    Descriptors.HallKierAlpha,
    Descriptors.Kappa1,
    Descriptors.Kappa2,
    Descriptors.Kappa3,
    Descriptors.Chi0v,
    Descriptors.Chi1v,
    Descriptors.Chi2v,
    Descriptors.Chi3v,
    Descriptors.Chi4v,
    Descriptors.BalabanJ,
    Descriptors.MaxAbsPartialCharge,
    Descriptors.MinPartialCharge,
    Descriptors.MaxPartialCharge,
    Descriptors.MinAbsPartialCharge,
    Descriptors.MaxAbsEStateIndex,
    Descriptors.MinEStateIndex,
    Descriptors.MaxEStateIndex,
    Descriptors.MinAbsEStateIndex,
    Descriptors.PEOE_VSA1,
    Descriptors.PEOE_VSA2,
    Descriptors.SMR_VSA1,
    Descriptors.SMR_VSA7,
    Descriptors.SlogP_VSA1,
    Descriptors.SlogP_VSA2,
    Descriptors.SlogP_VSA5,
    Descriptors.qed,
]


def _safe_float(v) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else float("nan")
    except Exception:
        return float("nan")


def _neutralize(mol: Chem.Mol | None) -> tuple[Chem.Mol | None, str]:
    if mol is None:
        return None, ""
    try:
        lf = _LARGEST_FRAG.choose(mol)
        nm = _UNCHARGER.uncharge(lf)
        Chem.SanitizeMol(nm)
        return nm, Chem.MolToSmiles(nm, canonical=True)
    except Exception:
        return mol, Chem.MolToSmiles(mol, canonical=True)


def _count_fp_to_np(fp, nbits: int) -> np.ndarray:
    arr = np.zeros(nbits, dtype=np.float32)
    if fp is None:
        return arr
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def _bit_fp_to_np(fp, nbits: int) -> np.ndarray:
    arr = np.zeros(nbits, dtype=np.float32)
    if fp is None:
        return arr
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def _gobbi_folded(mol: Chem.Mol | None, nbits: int = 1024) -> np.ndarray:
    arr = np.zeros(nbits, dtype=np.float32)
    if mol is None:
        return arr
    try:
        fp = Pharm2DGenerate.Gen2DFingerprint(mol, Gobbi_Pharm2D.factory)
        for b in fp.GetOnBits():
            arr[b % nbits] += 1.0
    except Exception:
        pass
    return arr


def _featurize_one(smi: str, domain: str):
    mol = Chem.MolFromSmiles(smi)
    nm, neut_smi = _neutralize(mol)
    if not neut_smi:
        neut_smi = smi

    if mol is None:
        rd2d = np.full(len(_DESC_FUNCS), np.nan, dtype=np.float32)
        rd2d_n = np.full(len(_NEUTRAL_DESC_FUNCS), np.nan, dtype=np.float32)
        alerts = compute_domain_alerts(None, None, domain)
        erg = np.zeros(315, dtype=np.float32)
        erg_n = np.zeros(315, dtype=np.float32)
        gobbi = np.zeros(1024, dtype=np.float32)
        m1 = np.zeros(1024, dtype=np.float32)
        m2 = np.zeros(2048, dtype=np.float32)
        m3 = np.zeros(2048, dtype=np.float32)
        fm2 = np.zeros(1024, dtype=np.float32)
        m2n = np.zeros(2048, dtype=np.float32)
        av = np.zeros(1024, dtype=np.float32)
        avn = np.zeros(1024, dtype=np.float32)
        maccs = np.zeros(167, dtype=np.float32)
        ap = np.zeros(1024, dtype=np.float32)
        tt = np.zeros(1024, dtype=np.float32)
        rdk = np.zeros(2048, dtype=np.float32)
    else:
        rd2d = np.array([_safe_float(fn(mol)) for fn in _DESC_FUNCS], dtype=np.float32)
        m_use = nm if nm is not None else mol
        rd2d_n = np.array([_safe_float(fn(m_use)) for fn in _NEUTRAL_DESC_FUNCS], dtype=np.float32)
        alerts = compute_domain_alerts(mol, nm, domain)
        try:
            erg = np.asarray(rdReducedGraphs.GetErGFingerprint(mol), dtype=np.float32)
        except Exception:
            erg = np.zeros(315, dtype=np.float32)
        try:
            erg_n = np.asarray(rdReducedGraphs.GetErGFingerprint(m_use), dtype=np.float32)
        except Exception:
            erg_n = np.zeros(315, dtype=np.float32)
        gobbi = _gobbi_folded(m_use, 1024)
        m1 = _count_fp_to_np(_MORGAN_R1.GetCountFingerprint(mol), 1024)
        m2 = _count_fp_to_np(_MORGAN_R2.GetCountFingerprint(mol), 2048)
        m3 = _count_fp_to_np(_MORGAN_R3.GetCountFingerprint(mol), 2048)
        fm2 = _count_fp_to_np(_FMORGAN_R2.GetCountFingerprint(mol), 1024)
        m2n = _count_fp_to_np(_MORGAN_R2.GetCountFingerprint(m_use), 2048)
        av = _count_fp_to_np(pyAvalonTools.GetAvalonCountFP(mol, nBits=1024), 1024)
        avn = _count_fp_to_np(pyAvalonTools.GetAvalonCountFP(m_use, nBits=1024), 1024)
        maccs = _bit_fp_to_np(MACCSkeys.GenMACCSKeys(mol), 167)
        ap = _count_fp_to_np(_ATOM_PAIR.GetCountFingerprint(mol), 1024)
        tt = _count_fp_to_np(_TOP_TORSION.GetCountFingerprint(mol), 1024)
        rdk = _bit_fp_to_np(_RDKIT_FP.GetFingerprint(mol), 2048)

    return (
        neut_smi,
        rd2d, rd2d_n, alerts, erg, erg_n, gobbi,
        m1, m2, m3, fm2, m2n, av, avn, maccs, ap, tt, rdk,
    )


def compute_rdkit_blocks(smiles_list: List[str], domain: str, workers: int = 8) -> Dict[str, np.ndarray]:
    keys = [
        "rdkit2d",
        "rdkit2d_neutral",
        "domain_alerts",
        "erg",
        "erg_neutral",
        "gobbi_2d",
        "morgan_r1_cnt",
        "morgan_r2_cnt",
        "morgan_r3_cnt",
        "fmorgan_r2_cnt",
        "morgan_r2_neutral_cnt",
        "avalon_cnt",
        "avalon_neutral_cnt",
        "maccs",
        "atom_pair_cnt",
        "top_torsion_cnt",
        "rdkit_fp",
    ]
    fn = partial(_featurize_one, domain=domain)
    if workers > 1 and len(smiles_list) >= 128:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(fn, smiles_list, chunksize=32))
    else:
        rows = [fn(s) for s in smiles_list]

    neutral_smiles = [r[0] for r in rows]
    out: Dict[str, np.ndarray] = {}
    for ki, k in enumerate(keys):
        out[k] = np.vstack([r[ki + 1] for r in rows]).astype(np.float32)
    out["_neutral_smiles"] = np.array(neutral_smiles, dtype=object)
    return out


def compute_pretrained_embeddings(
    neutral_smiles: List[str],
    batch_size: int = 64,
) -> Dict[str, np.ndarray]:
    """Compute frozen pretrained molecular transformer embeddings (zero bioassay leakage)."""
    from transformers import AutoModel, AutoTokenizer

    device = "cpu" if os.environ.get("FORCE_CPU") else ("mps" if torch.backends.mps.is_available() else "cpu")
    out: Dict[str, np.ndarray] = {}

    t0 = time.time()
    name = "ibm/MoLFormer-XL-both-10pct"
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    mod = AutoModel.from_pretrained(name, trust_remote_code=True, deterministic_eval=True).to(device).eval()
    embs = []
    with torch.no_grad():
        for i in range(0, len(neutral_smiles), batch_size):
            batch = neutral_smiles[i : i + batch_size]
            inp = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=202).to(device)
            emb = mod(**inp).pooler_output.detach().cpu().numpy().astype(np.float32)
            embs.append(emb)
    out["molformer"] = np.vstack(embs)
    del mod
    print(f"  molformer: {out['molformer'].shape} in {time.time() - t0:.1f}s", flush=True)

    for key, hf_name in [
        ("chemberta_mtr", "DeepChem/ChemBERTa-77M-MTR"),
        ("chemberta_mlm", "DeepChem/ChemBERTa-77M-MLM"),
    ]:
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(hf_name)
        mod = AutoModel.from_pretrained(hf_name, use_safetensors=True).to(device).eval()
        embs = []
        with torch.no_grad():
            for i in range(0, len(neutral_smiles), batch_size):
                batch = neutral_smiles[i : i + batch_size]
                inp = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
                hs = mod(**inp).last_hidden_state
                mask = inp["attention_mask"].unsqueeze(-1).float()
                pooled = (hs * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                embs.append(pooled.detach().cpu().numpy().astype(np.float32))
        out[key] = np.vstack(embs)
        del mod
        print(f"  {key}: {out[key].shape} in {time.time() - t0:.1f}s", flush=True)

    return out


@torch.no_grad()
def extract_gnn_embeddings(
    smiles_list: List[str],
    neutral_smiles: List[str],
    batch_size: int = 128,
) -> Dict[str, np.ndarray]:
    """Extract frozen zero-bioassay CheMeleon (mean + max pool) & ZINC15 GIN embeddings."""
    from gnn_backbones import (
        CheMeleonDMPNN,
        PretrainedGIN,
        collate_dmpnn_graphs,
        collate_gin_graphs,
        smiles_to_dmpnn_graph,
        smiles_to_gin_graph,
    )

    out: Dict[str, np.ndarray] = {}

    def _run_pass(smi_list: List[str], prefix: str):
        t0 = time.time()
        cm_path = WEIGHTS_DIR / "chemeleon" / "chemeleon_mp.pt"
        cm_model = CheMeleonDMPNN.from_checkpoint(cm_path, dropout=0.0).eval()
        dmpnn_graphs = [smiles_to_dmpnn_graph(s) for s in smi_list]
        cm_mean_chunks, cm_max_chunks = [], []
        for i in range(0, len(dmpnn_graphs), batch_size):
            V, E, ei, rev, bidx, ng = collate_dmpnn_graphs(dmpnn_graphs[i : i + batch_size])
            h_node = cm_model.forward_nodes(V, E, ei, rev)
            g_sum = torch.zeros((ng, cm_model.d_h), dtype=h_node.dtype)
            g_sum.index_add_(0, bidx, h_node)
            counts = torch.bincount(bidx, minlength=ng).clamp(min=1).unsqueeze(1).to(h_node.dtype)
            g_mean = g_sum / counts
            g_max = torch.full((ng, cm_model.d_h), -1e9, dtype=h_node.dtype)
            g_max.scatter_reduce_(0, bidx.unsqueeze(1).expand_as(h_node), h_node, reduce="amax", include_self=False)
            cm_mean_chunks.append(g_mean.cpu().numpy().astype(np.float32))
            cm_max_chunks.append(g_max.cpu().numpy().astype(np.float32))
        out[f"{prefix}chemeleon"] = np.vstack(cm_mean_chunks)
        out[f"{prefix}chemeleon_max"] = np.vstack(cm_max_chunks)
        print(f"  {prefix}chemeleon (mean+max): {out[f'{prefix}chemeleon'].shape} in {time.time() - t0:.1f}s", flush=True)

        t0 = time.time()
        gin_graphs = [smiles_to_gin_graph(s) for s in smi_list]
        for gname in ("contextpred", "masking", "edgepred", "infomax"):
            gin_path = WEIGHTS_DIR / "pretrain_gnns" / f"{gname}.pth"
            gin_model = PretrainedGIN.from_checkpoint(gin_path, drop_ratio=0.0).eval()
            chunks = []
            for i in range(0, len(gin_graphs), batch_size):
                batch = collate_gin_graphs(gin_graphs[i : i + batch_size])
                emb = gin_model.forward_graph(*batch).cpu().numpy().astype(np.float32)
                chunks.append(emb)
            out[f"{prefix}gin_{gname}"] = np.vstack(chunks)
        print(f"  {prefix}gin (4x300) in {time.time() - t0:.1f}s", flush=True)

    _run_pass(smiles_list, prefix="")
    _run_pass(neutral_smiles, prefix="neutral_")
    return out
