"""Bounded research export: frozen open backbone, train-only fusion, integer JPY.

Uses the publishers' Transformers loader and chat templates. Representation
pooling and the public fusion head are the existing Umbraind research task,
not a claim about the publishers' generative benchmarks.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np

from app.cases import get_case
from app.mpc.confidential_credit_export import (
    CLASSES, F, HORIZONS, POLICY_ANCHORS, SYSTEM_PROMPTS, _fit_pca,
    _extract_policy_gates_with_gemma, _fixed_mlp_forward, _truth_logic_vector,
    encode_credit_target_p0_only, encode_reference_vault, factual_logic_q24,
)
from app.mpc.confidential_live import digest, reference_yen, integer_yen_features
from app.mpc.learned_fusion_export import generate, state_digest
from app.mpc.official_spdz_export import OWNER_BANKS, _facts_payload, _query_payload


def load_encoder(spec: dict, bundle: Path):
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(8)
    if spec["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Declared CUDA device unavailable; no fallback")
    snapshot = Path(snapshot_download(spec["model_id"], revision=spec["revision"],
        token=False, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "README.md", "LICENSE"]))
    if snapshot.name != spec["revision"] or digest(snapshot/"model.safetensors") != spec["weight_sha256"]:
        raise RuntimeError("Pinned model weights differ from the official model manifest")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
        dtype=torch.float32, attn_implementation="eager").to(spec["device"]).eval().requires_grad_(False)
    bundle.mkdir(exist_ok=True)
    for name in ("README.md", "config.json", "tokenizer_config.json", "generation_config.json", "LICENSE"):
        if (snapshot/name).exists():
            (bundle/("official-"+name)).write_bytes((snapshot/name).read_bytes())

    def embed(model, tokenizer, text):
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": text}],
            tokenize=False, **spec["chat_template_kwargs"])
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        if encoded.input_ids.shape[1] > spec["context_limit"]:
            raise ValueError("Complete input exceeds the declared official context limit; no truncation")
        with torch.inference_mode():
            hidden = model.model(**encoded, use_cache=False).last_hidden_state[0]
            vec = hidden.mean(dim=0).float().cpu().numpy().astype(np.float64)
        if vec.shape != (model.config.hidden_size,) or not np.isfinite(vec).all():
            raise RuntimeError("Malformed backbone representation")
        return vec/(np.linalg.norm(vec)+1e-12), int(encoded.input_ids.shape[1]), hashlib.sha256(prompt.encode()).hexdigest()
    return model, tokenizer, embed


def diagnose_policy(root: Path, output: Path, manifest: dict) -> dict:
    """One declared diagnostic of the saved failed whole candidate; no fitting."""
    model, tokenizer, embed = load_encoder(manifest["open_model"], output/"bundle")
    before = state_digest(model)
    anchors = np.stack([embed(model, tokenizer, t)[0] for t in POLICY_ANCHORS])
    neutral = embed(model, tokenizer, "General financial review.")[0]
    rows = []
    for bank in OWNER_BANKS:
        text = SYSTEM_PROMPTS[bank]
        gates, vec, tokens, h = _extract_policy_gates_with_gemma(
            model, tokenizer, text, anchors, neutral, embed_text=embed)
        rows.append({"owner":bank,"cosine_domain_scores":(anchors[:3]@vec).tolist(),
            "legacy_gates":gates.tolist(),"tokens":tokens,"prompt_sha256":h,
            "declared_domain_lines":re.findall(r"^Domain:.*$",text,re.MULTILINE),
            "declared_rule_headers":re.findall(r"^Rule \d+ \([^)]+\):",text,re.MULTILINE)})
    after = state_digest(model)
    if before != after:
        raise RuntimeError("Frozen backbone changed during diagnostic")
    result = {"diagnostic":"policy_routing","native_executed":False,"training_executed":False,
        "model_id":manifest["open_model"]["model_id"],"rows":rows,
        "legacy_domain_counts":np.sum([r["legacy_gates"][:3] for r in rows],axis=0).tolist(),
        "original_parameter_sha256_before":before,"original_parameter_sha256_after":after}
    (output/"policy-diagnostic.json").write_text(json.dumps(result,indent=2))
    return result


def declared_policy_domain(text: str) -> int:
    """Compile the existing canonical Domain declaration, independent of owner.

    This is a typed field in the fixed policy schema, not free-text semantic
    classification. Ambiguous/unknown declarations require a new policy schema.
    """
    fields = re.findall(r"^Domain:[^\n]+$",text,re.MULTILINE)
    if len(fields) != 1:
        raise ValueError("Policy requires exactly one declared Domain field")
    value = fields[0].strip().removesuffix(".")
    vocabulary = [anchor.split(".",1)[0] for anchor in POLICY_ANCHORS[:3]]
    if value not in vocabulary:
        raise ValueError("Policy Domain is outside the declared circuit vocabulary")
    return vocabulary.index(value)


def prepare(root: Path, output: Path, manifest: dict) -> dict:
    import torch
    import transformers

    started = time.monotonic()
    spec = manifest["open_model"]
    bundle = output/"bundle"
    model, tokenizer, embed = load_encoder(spec,bundle)
    before = state_digest(model)

    anchors = np.stack([embed(model, tokenizer, t)[0] for t in POLICY_ANCHORS])
    neutral = embed(model, tokenizer, "General financial review.")[0]
    policy_encoder = spec.get("policy_encoder","cosine-anchors")
    if policy_encoder not in ("cosine-anchors","declared-domain"):
        raise ValueError("Unknown declared policy encoder; no fallback")
    def policy(party):
        text = SYSTEM_PROMPTS[OWNER_BANKS[party]]
        gates,vec,tokens,prompt_hash = _extract_policy_gates_with_gemma(
            model,tokenizer,text,anchors,neutral,embed_text=embed)
        if policy_encoder == "declared-domain":
            gates[:3] = 0.0
            gates[declared_policy_domain(text)] = 1.0
        return gates,vec,tokens,prompt_hash
    base_policy = [policy(p) for p in range(3)]
    pm, pc = _fit_pca(np.stack([x[1] for x in base_policy]), 3)
    def prompt_vector(row):
        gates, vec, _, _ = row
        return np.r_[gates, (vec-pm)@pc, vec.mean()]

    train = generate(manifest["training_seed"], 64, "train")
    holdout = generate(manifest["holdout_seed"], 32, "holdout")
    authored = []
    for cid in manifest["case_ids"]:
        case = get_case(cid)
        authored.append({"case_id": cid, "group": "authored", "query": _query_payload(case.query),
            "facts": [_facts_payload(case.file_for(b).fallback.model_copy(deep=True)) for b in OWNER_BANKS],
            "authored_class": case.expected})
    evaluation = holdout+authored
    rows = train+evaluation
    def identity(row):
        return hashlib.sha256(json.dumps({"query":row["query"],"facts":row["facts"]},sort_keys=True).encode()).hexdigest()
    train_ids = {identity(r) for r in train}
    eval_ids = {identity(r) for r in evaluation}
    if len(train_ids)!=64 or len(eval_ids)!=len(evaluation) or train_ids & eval_ids:
        raise RuntimeError("Training/evaluation overlap or duplicate")
    (bundle/"synthetic-corpus.json").write_text(json.dumps({"train":train,"evaluation":evaluation,
        "training_seed":manifest["training_seed"],"holdout_seed":manifest["holdout_seed"],
        "truth_provider":"existing structured oracle; not a real banking outcome",
        "evaluation_used_for_training":False},indent=2))
    setup_seconds = time.monotonic()-started
    feature_started = time.monotonic()
    targets, target_vectors, refs, ref_vectors = [], [], [[],[],[]], [[],[],[]]
    prompts, yen, audits = [[],[],[]], [[],[],[]], []
    for index, row in enumerate(rows):
        tick = time.monotonic()
        ts, tv, tm = encode_credit_target_p0_only(0, row["query"], SYSTEM_PROMPTS["harbor"],
                                                model, tokenizer, embed_text=embed)
        targets.append(ts);target_vectors.append(tv)
        record = {"case_id":row["case_id"],"group":row["group"],"target":tm,"references":[],"policies":[]}
        for party, bank in enumerate(OWNER_BANKS):
            pr = policy(party) if index>=64 else base_policy[party]
            prompts[party].append(prompt_vector(pr))
            rs, rv, rm = encode_reference_vault(party,bank,row["facts"][party],SYSTEM_PROMPTS[bank],
                                              None,model,tokenizer,embed_text=embed)
            refs[party].append(rs);ref_vectors[party].append(rv)
            yen[party].append(reference_yen(row["facts"][party]))
            record["references"].append(rm)
            record["policies"].append({"gates":pr[0].tolist(),"tokens":pr[2],"prompt_sha256":pr[3],
                                       "domain_encoder":policy_encoder})
        record.update(encoder_seconds=time.monotonic()-tick, case_specific_forwards=7 if index>=64 else 4)
        audits.append(record)
        if index in (0,63,len(rows)-1):print("Encoded",index+1,"of",len(rows),flush=True)
    tvec = np.stack(target_vectors)
    tmean, tcomp = _fit_pca(tvec[:64],4)
    rmean, rcomp = _fit_pca(np.concatenate([np.stack(x[:64]) for x in ref_vectors]),6)
    target = np.rint(np.c_[np.stack(targets),(tvec-tmean)@tcomp]*F).astype(np.int64)
    prompt = [np.rint(np.stack(x)*F).astype(np.int64) for x in prompts]
    ref = [np.rint(np.c_[np.stack(refs[p]),(np.stack(ref_vectors[p])-rmean)@rcomp]*F).astype(np.int64) for p in range(3)]
    joint = integer_yen_features(target,prompt,ref,yen,[r["query"]["facility_amount"] for r in rows],
                                [r["query"]["horizon_months"] for r in rows])
    feature_seconds = time.monotonic()-feature_started
    np.savez(bundle/"projections.npz",prompt_mean=pm,prompt_components=pc,target_mean=tmean,
             target_components=tcomp,ref_mean=rmean,ref_components=rcomp)
    x = torch.tensor(joint[:64]/F,dtype=torch.float32)
    truth = [_truth_logic_vector(r["facts"],r["query"]) for r in train]
    y = torch.tensor([CLASSES.index(t[0]) for t in truth])
    yl = torch.tensor([t[1] for t in truth],dtype=torch.float32)
    tick = time.monotonic()
    torch.manual_seed(20261015)
    l1,l2 = torch.nn.Linear(48,32),torch.nn.Linear(32,9)
    mask = torch.ones(48)*0.25
    mask[[10,11,12,13,14]]=0.0005
    mask[[0,2,3,4,5,6,7,8,9,15,20,21,22]]=0.05
    opt = torch.optim.AdamW([*l1.parameters(),*l2.parameters()],lr=0.04,weight_decay=0)
    for _ in range(900):
        opt.zero_grad()
        out = l2(torch.relu(l1(x)))
        loss = torch.nn.functional.cross_entropy(out[:,:4],y)+1.2*torch.nn.functional.binary_cross_entropy_with_logits(out[:,4:],yl)
        loss = loss+((l1.weight*mask[None,:])**2).sum()+0.001*(l2.weight**2).sum()
        loss.backward();opt.step()
    training_seconds = time.monotonic()-tick
    weights = [np.rint(v.detach().numpy().astype(np.float64)*F).astype(np.int64) for v in (l1.weight,l1.bias,l2.weight,l2.bias)]
    w1,b1,w2,b2 = weights
    # Same sfix numeric bounds as the live exporter, checked before native use.
    bound = (np.abs(joint.astype(object))@np.abs(w1.astype(object)).T)//F+np.abs(b1)
    out_bound = bound@np.abs(w2.astype(object)).T//F+np.abs(b2)
    if max(max(abs(int(x)) for x in joint.flat),max(map(int,bound.flat)),max(map(int,out_bound.flat)))>=2**47:
        raise ValueError("Actual features or head products exceed the pinned sfix domain")
    (bundle/"public-weights.txt").write_text("\n".join(str(int(x)) for w in weights for x in w.flat)+"\n")
    scores = _fixed_mlp_forward(joint[64:],w1,b1,w2,b2)
    predicted = scores[:,:4].argmax(1)
    logic = factual_logic_q24(joint[64:],predicted)
    cases=[]
    for i,row in enumerate(evaluation):
        label,bits = _truth_logic_vector(row["facts"],row["query"])
        cases.append({"case_id":row["case_id"],"group":row["group"],"authored_class":label,
            "authored_logic_bits":bits,"synthetic_fixed_class":CLASSES[predicted[i]],
            "synthetic_fixed_logic_bits":logic[i].tolist()})
    hashes={}
    for party in range(3):
        lines=[]
        # MP-SPDZ consumes whole matrices before the next field, not row tuples.
        if party==0:
            lines.extend(target[64:].flat)
            lines.extend(r["query"]["facility_amount"] for r in evaluation)
        lines.extend(prompt[party][64:].flat)
        lines.extend(ref[party][64:].flat)
        lines.extend(np.asarray(yen[party][64:],dtype=np.int64).flat)
        rel=f"party-{party}/Player-Data/Input-P{party}-0"
        path=bundle/rel;path.parent.mkdir(parents=True)
        path.write_text("\n".join(str(int(x)) for x in lines)+"\n");hashes[rel]=digest(path)
    after=state_digest(model)
    if before!=after:raise RuntimeError("Frozen backbone parameters changed")
    result={"model_id":spec["model_id"],"checkpoint_revision":spec["revision"],
        "checkpoint_weight_sha256":spec["weight_sha256"],"original_parameter_sha256_before":before,
        "original_parameter_sha256_after":after,"weights_modified":False,"training_executed":True,
        "training_scope":"only separate48-32-9 fusion,64synthetictrain; original backbone frozen",
        "integer_yen":True,"case_count":len(evaluation),"cases":cases,"input_sha256":hashes,
        "public_weights_sha256":digest(bundle/"public-weights.txt"),"projection_sha256":digest(bundle/"projections.npz"),
        "corpus_sha256":digest(bundle/"synthetic-corpus.json"),"encoder_audit":audits[64:],
        "base_policy_gates":[p[0].tolist() for p in base_policy],"policy_encoder":policy_encoder,
        "runtime":{"torch":torch.__version__,"transformers":transformers.__version__,"device":str(model.device),
                   "dtype":"float32","attention":"eager","chat_template_kwargs":spec["chat_template_kwargs"]},
        "timing":{"setup_seconds":setup_seconds,"all_feature_seconds":feature_seconds,
                  "fusion_training_seconds":training_seconds,"export_seconds":time.monotonic()-started},
        "dp_channel":{"same_class_weight":2**32,"each_other_class_weight":0,"exact_privacy_parameter":None},
        "evaluation_summary":{"population":"32freshsyntheticholdout+7authoredsmoke; no generalization or adoption claim"}}
    (bundle/"export-receipt.json").write_text(json.dumps(result,indent=2))
    return result
