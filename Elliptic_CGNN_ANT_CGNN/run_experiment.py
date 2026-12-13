#!/usr/bin/env python
"""Matched YelpChi CGNN vs ANT-CGNN experiment; based on project notebook implementation."""
from pathlib import Path
import os, json, time, random, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import softmax
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score, confusion_matrix,
    roc_auc_score, average_precision_score)
from scipy.stats import ttest_rel
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = ROOT / "Elliptic_CGNN_ANT_CGNN"
DATA_DIR = EXPERIMENT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
FEATURES_PATH = RAW_DIR / "elliptic_txs_features.csv"
EDGES_PATH = RAW_DIR / "elliptic_txs_edgelist.csv"
CLASSES_PATH = RAW_DIR / "elliptic_txs_classes.csv"
OUT_DIR = EXPERIMENT_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_RUNS = 10
SEEDS = list(range(27, 37))
EPOCHS = 5
BATCH_SIZE = 16
FANOUT = 10
HIDDEN = 64
LR = 0.01
WEIGHT_DECAY = 1e-4
TAU = 0.8
LAMBDA_CSD = 1.0
BETA_CL = 1.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
print("Device:", DEVICE, "| output:", OUT_DIR.resolve())

# The paper's Elliptic row is the labeled-only induced graph with 93 local features.
# The public release also contains unknown-label transactions and 72 extra aggregated features.
features_df = pd.read_csv(FEATURES_PATH, header=None, usecols=[0, 1, *range(2, 95)], dtype={0: "string"})
classes_df = pd.read_csv(CLASSES_PATH, dtype={"txId": "string", "class": "string"})
edges_df = pd.read_csv(EDGES_PATH, dtype={"txId1": "string", "txId2": "string"})
if features_df.shape[1] != 95:
    raise ValueError(f"Expected ID + timestep + 93 selected features, found {features_df.shape[1]} columns")
class_lookup = dict(zip(classes_df["txId"].astype(str), classes_df["class"].astype(str)))
feature_txids = features_df.iloc[:, 0].astype(str)
feature_labels = feature_txids.map(class_lookup)
known_mask = feature_labels.isin(["1", "2"])
known_txids = feature_txids.loc[known_mask].reset_index(drop=True)
known_labels = feature_labels.loc[known_mask].astype(str).reset_index(drop=True)
# Keep the first 93 transaction-local numeric attributes; omit timestep and aggregated features.
x_np = features_df.loc[known_mask].iloc[:, 2:95].to_numpy(dtype=np.float32, copy=True)
y_np = (known_labels.to_numpy() == "1").astype(np.int64)  # 1=illicit, 0=licit
node_map = pd.Series(np.arange(len(known_txids), dtype=np.int64), index=known_txids)
edge_src = edges_df["txId1"].astype(str).map(node_map)
edge_dst = edges_df["txId2"].astype(str).map(node_map)
keep_edges = edge_src.notna() & edge_dst.notna()
edge_index = torch.from_numpy(np.vstack([edge_src[keep_edges].to_numpy(dtype=np.int64), edge_dst[keep_edges].to_numpy(dtype=np.int64)]))
edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1).contiguous()
x = torch.from_numpy(x_np).contiguous()
y = torch.from_numpy(y_np)
assert x.shape[1] == 93 and y.numel() == x.size(0)
assert edge_index.shape[0] == 2 and (edge_index.numel() == 0 or int(edge_index.max()) < x.size(0))
all_idx = np.arange(y.numel())
train_np, remain_np = train_test_split(all_idx, test_size=0.9, random_state=27, stratify=y.numpy())
val_np, test_np = train_test_split(remain_np, test_size=2/3, random_state=27, stratify=y.numpy()[remain_np])
train_idx, val_idx, test_idx = (torch.as_tensor(a, dtype=torch.long) for a in (train_np, val_np, test_np))
rng = np.random.default_rng(27)
train_y = y[train_idx]
fraud_pool = train_idx[train_y == 1].numpy()
normal_pool = train_idx[train_y == 0].numpy()
if not len(fraud_pool) or not len(normal_pool): raise ValueError("Training split lacks a label class")
normal_count = min(len(normal_pool), max(1, round(len(normal_pool) / len(fraud_pool))))
labelled = torch.tensor(np.concatenate([rng.choice(fraud_pool, 1, replace=False), rng.choice(normal_pool, normal_count, replace=False)]), dtype=torch.long)
unlabelled = train_idx[~torch.isin(train_idx, labelled)]
assert not set(train_idx.tolist()).intersection(val_idx.tolist())
assert not set(train_idx.tolist()).intersection(test_idx.tolist())
assert not set(val_idx.tolist()).intersection(test_idx.tolist())
print(f"Elliptic labeled graph: {x.size(0):,} nodes, {x.size(1)} features, {edge_index.size(1):,} induced edges")
print(f"Classes: licit={(y==0).sum().item():,}, illicit={(y==1).sum().item():,}; illicit rate={(y.float().mean().item()*100):.2f}%")
paper_stats=(x.size(0),edge_index.size(1),x.size(1),int((y==0).sum()),int((y==1).sum()))
expected_stats=(46564,73248,93,42019,4545)
if paper_stats != expected_stats:
    raise ValueError(f"Prepared Elliptic graph does not match the paper's labeled-only dataset row: expected {expected_stats}, got {paper_stats}")
print(f"Split: train={len(train_idx):,}, val={len(val_idx):,}, test={len(test_idx):,}; labelled={len(labelled)} ({int(y[labelled].sum())} illicit), unlabelled={len(unlabelled):,}")
summary={"source":"PyTorch Geometric EllipticBitcoinDataset mirror","nodes":int(x.size(0)),"edges":int(edge_index.size(1)),"features":int(x.size(1)),"licit":int((y==0).sum()),"illicit":int((y==1).sum()),"unknown_excluded":int((classes_df["class"].astype(str)=="unknown").sum()),"feature_columns":"first 93 local numeric features; timestep and aggregated 72 excluded","split":"stratified random 10/30/60, seed 27"}
(OUT_DIR/"dataset_summary.json").write_text(json.dumps(summary,indent=2))
mu = x[train_idx].mean(0)
sd = x[train_idx].std(0).clamp(min=1e-8)
x = ((x - mu) / sd).contiguous()
index_dir = DATA_DIR / "processed" / "neighbour_index"
index_dir.mkdir(parents=True, exist_ok=True)
offset_path, neighbour_path = index_dir / "offsets.npy", index_dir / "neighbors.npy"
if not offset_path.exists() or not neighbour_path.exists():
    print("Building incoming-neighbour index...")
    dst, src = edge_index[1].numpy(), edge_index[0].numpy()
    order = np.argsort(dst, kind="stable")
    dst_sorted, src_sorted = dst[order], src[order]
    offsets = np.concatenate(([0], np.cumsum(np.bincount(dst_sorted, minlength=len(y))))).astype(np.int64)
    np.save(offset_path, offsets)
    np.save(neighbour_path, src_sorted.astype(np.int32))
offsets = np.load(offset_path, mmap_mode="r")
neighbours = np.load(neighbour_path, mmap_mode="r")

class CSD(nn.Module):
    def __init__(self, in_dim, hidden=64):
        super().__init__()
        h = hidden // 2
        self.input_projection = nn.Linear(in_dim, hidden)
        self.normal_projection = nn.Linear(h, h)
        self.abnormal_projection = nn.Linear(h, h)
    def forward(self, z):
        h = F.leaky_relu(self.input_projection(z))
        a, b = torch.chunk(h, 2, dim=1)
        return self.normal_projection(a), self.abnormal_projection(b)

class DenoisingAttention(nn.Module):
    def __init__(self, h=32):
        super().__init__()
        self.attention_projection = nn.Linear(h, h)
        self.attention_score = nn.Linear(h, 1, bias=False)
    def forward(self, normal, abnormal, ei):
        src, dst = ei
        z = torch.tanh(self.attention_projection(normal[src] + abnormal[src]))
        scores = self.attention_score(z)
        alpha = softmax(scores, index=dst, num_nodes=normal.size(0))
        return alpha * normal[src] + (1-alpha) * abnormal[src], alpha

class Aggregation(nn.Module):
    def __init__(self, h=32):
        super().__init__()
        self.update_projection = nn.Linear(h, h)
    def forward(self, centers, messages, ei):
        n = centers.size(0); dst = ei[1]
        agg = torch.zeros_like(centers)
        if messages.numel(): agg.index_add_(0, dst, messages)
        deg = torch.bincount(dst, minlength=n).to(centers.dtype)
        return self.update_projection(centers + agg / deg.clamp(min=1).sqrt().unsqueeze(1))

class SFP(nn.Module):
    def forward(self, normal, abnormal, alpha, ei):
        src = ei[0]
        ne, ae = normal[src], abnormal[src]
        ni = torch.rand(ne.shape, device=ne.device).argsort(dim=1)
        ai = torch.rand(ae.shape, device=ae.device).argsort(dim=1)
        alpha = alpha.view(-1, 1)
        return alpha * torch.gather(ne,1,ni) + (1-alpha)*ae, alpha*ne + (1-alpha)*torch.gather(ae,1,ai)

class Trust(nn.Module):
    def __init__(self, h=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2*h,h), nn.ReLU(), nn.Linear(h,1), nn.Sigmoid())
    def forward(self, center, neighbour):
        return self.net(torch.cat([center, neighbour], dim=1))

class FraudModel(nn.Module):
    def __init__(self, in_dim, use_trust):
        super().__init__()
        self.use_trust = use_trust
        self.csd = CSD(in_dim, HIDDEN)
        self.attn = DenoisingAttention(HIDDEN//2)
        self.agg = Aggregation(HIDDEN//2)
        self.sfp = SFP()
        self.classifier = nn.Sequential(nn.Linear(HIDDEN//2,64), nn.ReLU(), nn.Linear(64,2))
        self.trust = Trust(HIDDEN//2) if use_trust else None
    def forward(self, bx, ei, seed_local):
        normal, abnormal = self.csd(bx)
        centers = normal + abnormal
        messages, alpha = self.attn(normal, abnormal, ei)
        trust = self.trust(centers[ei[1]], centers[ei[0]]) if self.use_trust else None
        weighted = messages * trust if trust is not None else messages
        original_nodes = self.agg(centers, weighted, ei)
        original_logits = self.classifier(original_nodes[seed_local])
        pn, pa = self.sfp(normal, abnormal, alpha, ei)
        if trust is not None:
            pn, pa = pn*trust, pa*trust
        normal_nodes = self.agg(centers, pn, ei)
        abnormal_nodes = self.agg(centers, pa, ei)
        return {"original_logits":original_logits,
                "normal_logits":self.classifier(normal_nodes[seed_local]),
                "abnormal_logits":self.classifier(abnormal_nodes[seed_local]),
                "normal_features":normal, "abnormal_features":abnormal,
                "alpha":alpha, "trust":trust}


def sample_neighbours(seed_nodes, rng):
    sampled_nodes = set(map(int, seed_nodes))
    edges = []
    for node in map(int, seed_nodes):
        a, b = int(offsets[node]), int(offsets[node+1])
        ns = np.asarray(neighbours[a:b])
        if len(ns) > FANOUT:
            ns = rng.choice(ns, size=FANOUT, replace=False)
        for q in ns:
            q = int(q); edges.append((q,node)); sampled_nodes.add(q)
    nodes = torch.tensor(sorted(sampled_nodes), dtype=torch.long)
    mapping = {int(v):i for i,v in enumerate(nodes.tolist())}
    if edges:
        ei = torch.tensor([[mapping[s] for s,d in edges],
                           [mapping[d] for s,d in edges]], dtype=torch.long)
    else: ei = torch.empty((2,0), dtype=torch.long)
    return nodes, ei

def make_batch(centres, rng):
    nodes, ei = sample_neighbours(centres, rng)
    mapping = {int(v):i for i,v in enumerate(nodes.tolist())}
    seed_local = torch.tensor([mapping[int(v)] for v in centres], dtype=torch.long)
    return {"nodes":nodes, "x":x[nodes].to(DEVICE),
            "ei":ei.to(DEVICE), "seed_local":seed_local.to(DEVICE),
            "centres":torch.as_tensor(centres,dtype=torch.long)}

def csd_loss(nf, af, labels):
    feats = torch.where((labels==0).unsqueeze(1), nf, af)
    feats = F.normalize(feats, p=2, dim=1)
    sim = feats @ feats.T / TAU
    same = labels[:,None] == labels[None,:]
    eye = torch.eye(len(labels),dtype=torch.bool,device=labels.device)
    pos, neg = same & ~eye, ~same
    valid = pos.any(1) & neg.any(1)
    if not valid.any(): return feats.sum()*0.0
    vals=[]
    for k in torch.where(valid)[0]:
        vals.append(-(sim[k][pos[k]] - torch.logsumexp(sim[k][neg[k]],0)).mean())
    return torch.stack(vals).mean()

def consistency_loss(orig, normal, abnormal):
    po, pn, pa = F.softmax(orig,1), F.softmax(normal,1), F.softmax(abnormal,1)
    sn = F.cosine_similarity(po,pn,dim=1)
    sa = F.cosine_similarity(po,pa,dim=1).clamp(1e-8,1.0)
    return -(sn * torch.log(sa)).mean()

# Precompute matched batch plans: identical centres and sampled neighbourhoods
# across all three models within each run/epoch.
def build_epoch_plans(seed):
    rng = np.random.default_rng(seed)
    plans=[]
    for ep in range(EPOCHS):
        order = rng.permutation(unlabelled.numpy())
        ep_batches=[]
        for start in range(0,len(order),BATCH_SIZE):
            ub = order[start:start+BATCH_SIZE]
            centres = np.concatenate([labelled.numpy(),ub])
            ep_batches.append(make_batch(centres,rng))
        plans.append(ep_batches)
    return plans

def build_eval_batches(nodes, seed):
    rng=np.random.default_rng(seed)
    out=[]
    arr=nodes.numpy()
    for st in range(0,len(arr),BATCH_SIZE):
        out.append(make_batch(arr[st:st+BATCH_SIZE],rng))
    return out

def run_forward(model, batch):
    return model(batch["x"],batch["ei"],batch["seed_local"])

def evaluate(model, batches, node_ids):
    model.eval(); probs=[]
    with torch.no_grad():
        for b in batches:
            o=run_forward(model,b)
            probs.append(F.softmax(o["original_logits"],1)[:,1].cpu())
    p=torch.cat(probs).numpy()
    yy=y[node_ids].numpy()
    return p,yy

def choose_threshold(prob, truth):
    # Exact validation macro-F1 search, vectorized over the same candidates.
    candidates=np.unique(np.concatenate([np.linspace(.01,.99,99),prob]))
    order=np.argsort(prob, kind="stable")
    sorted_prob=prob[order]
    sorted_truth=truth[order].astype(np.int64)
    positions=np.searchsorted(sorted_prob,candidates,side="left")
    prefix_pos=np.concatenate(([0],np.cumsum(sorted_truth)))
    total_pos=int(sorted_truth.sum()); total_neg=len(sorted_truth)-total_pos
    tp=total_pos-prefix_pos[positions]
    fp=(len(sorted_truth)-positions)-tp
    fn=total_pos-tp; tn=total_neg-fp
    f1_pos=np.divide(2*tp,2*tp+fp+fn,out=np.zeros_like(tp,dtype=float),where=(2*tp+fp+fn)>0)
    f1_neg=np.divide(2*tn,2*tn+fp+fn,out=np.zeros_like(tn,dtype=float),where=(2*tn+fp+fn)>0)
    scores=(f1_pos+f1_neg)/2
    return float(candidates[int(np.argmax(scores))])

def metric_row(method, seed, split_name, prob, truth, threshold, seconds):
    pred=(prob>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(truth,pred,labels=[0,1]).ravel()
    return {"method":method,"seed":seed,"split":split_name,"threshold":threshold,
        "accuracy":accuracy_score(truth,pred),
        "balanced_accuracy":balanced_accuracy_score(truth,pred),
        "macro_f1":f1_score(truth,pred,average="macro",zero_division=0),
        "macro_precision":precision_score(truth,pred,average="macro",zero_division=0),
        "macro_recall":recall_score(truth,pred,average="macro",zero_division=0),
        "fraud_precision":precision_score(truth,pred,pos_label=1,zero_division=0),
        "fraud_recall":recall_score(truth,pred,pos_label=1,zero_division=0),
        "fraud_f1":f1_score(truth,pred,pos_label=1,zero_division=0),
        "roc_auc":roc_auc_score(truth,prob),
        "pr_auc":average_precision_score(truth,prob),
        "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),
        "training_seconds":seconds}


partial_path=OUT_DIR/"partial_run_results.csv"
history_path=OUT_DIR/"loss_history.csv"
all_rows=pd.read_csv(partial_path).to_dict("records") if partial_path.exists() else []
histories=pd.read_csv(history_path).to_dict("records") if history_path.exists() else []
completed_pairs={(row["method"],int(row["seed"])) for row in all_rows}
prediction_rows=[]
for run_no, seed in enumerate(SEEDS,1):
    print(f"\n========== RUN {run_no}/{N_RUNS} | seed={seed} ==========")
    if all((method,seed) in completed_pairs for method in ("CGNN","ANT_CGNN")):
        print("Both methods already complete; reusing saved results.")
        continue
    plans=build_epoch_plans(seed)
    val_batches=build_eval_batches(val_idx,seed+10000)
    test_batches=build_eval_batches(test_idx,seed+20000)
    for method,use_trust in [("CGNN",False),("ANT_CGNN",True)]:
        if (method,seed) in completed_pairs:
            print(f"{method} seed {seed} already complete; reusing saved results.")
            continue
        # Matched initialization seed. Ablation is the no-trust form of ANT.
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        model=FraudModel(x.size(1),use_trust=use_trust).to(DEVICE)
        # Both models use the same class-weighted CE, computed from the same 22 labels.
        counts=torch.bincount(y[labelled],minlength=2).float()
        weights=(len(labelled)/(2*counts)).to(DEVICE)
        optimizer=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)
        t0=time.time(); hist=[]
        for ep, batches in enumerate(plans,1):
            model.train(); sums=np.zeros(4,dtype=float)
            for b in batches:
                optimizer.zero_grad(set_to_none=True)
                out=run_forward(model,b)
                lab_idx=torch.arange(len(labelled),device=DEVICE)
                unlab_idx=torch.arange(len(labelled),len(b["centres"]),device=DEVICE)
                targets=y[b["centres"][:len(labelled)]].to(DEVICE)
                ce=F.cross_entropy(out["original_logits"][lab_idx],targets,weight=weights)
                local_lab=b["seed_local"][lab_idx]
                csd=csd_loss(out["normal_features"][local_lab],
                             out["abnormal_features"][local_lab],targets)
                cl=consistency_loss(out["original_logits"][unlab_idx],
                                    out["normal_logits"][unlab_idx],
                                    out["abnormal_logits"][unlab_idx])
                loss=ce+LAMBDA_CSD*csd+BETA_CL*cl
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss: {method}, seed={seed}, epoch={ep}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=5.0)
                optimizer.step()
                sums += [ce.item(),csd.item(),cl.item(),loss.item()]
            avg=sums/max(1,len(batches))
            hist.append({"method":method,"seed":seed,"epoch":ep,
                         "ce":avg[0],"csd":avg[1],"consistency":avg[2],"total":avg[3]})
            print(f"{method:18s} epoch {ep}/{EPOCHS} | total={avg[3]:.5f}")
        seconds=time.time()-t0
        vp,vy=evaluate(model,val_batches,val_idx)
        threshold=choose_threshold(vp,vy)
        tp,ty=evaluate(model,test_batches,test_idx)
        row=metric_row(method,seed,"test",tp,ty,threshold,seconds)
        row["validation_macro_f1_at_selected_threshold"]=f1_score(vy,(vp>=threshold).astype(int),average="macro",zero_division=0)
        all_rows.append(row); histories.extend(hist); completed_pairs.add((method,seed))
        np.savez_compressed(OUT_DIR/f"{method}_seed_{seed}_predictions.npz",
                            validation_prob=vp,validation_y=vy,test_prob=tp,test_y=ty)
        torch.save({"model":model.state_dict(),"seed":seed,"method":method,
                    "threshold":threshold,"config":{"epochs":EPOCHS,"batch_size":BATCH_SIZE,
                    "fanout":FANOUT,"lr":LR,"weight_decay":WEIGHT_DECAY}},
                   OUT_DIR/f"{method}_seed_{seed}_checkpoint.pt")
        print(f"{method}: threshold={threshold:.3f} | TEST Macro-F1={row['macro_f1']:.4f} | Fraud recall={row['fraud_recall']:.4f}")
        del model,optimizer
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    pd.DataFrame(all_rows).to_csv(OUT_DIR/"partial_run_results.csv",index=False)
    pd.DataFrame(histories).to_csv(OUT_DIR/"loss_history.csv",index=False)


results=pd.DataFrame(all_rows)
results.to_csv(OUT_DIR/"all_test_metrics.csv",index=False)
summary=(results.groupby("method")[["accuracy","balanced_accuracy","macro_f1",
    "macro_precision","macro_recall","fraud_precision","fraud_recall","fraud_f1",
    "roc_auc","pr_auc","training_seconds"]]
    .agg(["mean","std"]).round(5))
summary.to_csv(OUT_DIR/"summary_mean_std.csv")
metric_names=["accuracy","balanced_accuracy","macro_f1","macro_precision","macro_recall",
              "fraud_precision","fraud_recall","fraud_f1","roc_auc","pr_auc","training_seconds"]
ci_rows=[]
for method, sub in results.groupby("method"):
    for metric in metric_names:
        vals=sub[metric].dropna()
        mean=float(vals.mean()); sd=float(vals.std(ddof=1))
        half=2.262*sd/np.sqrt(len(vals)) if len(vals)==10 else 1.96*sd/np.sqrt(len(vals))
        ci_rows.append({"method":method,"metric":metric,"mean":mean,"std":sd,
                        "ci95_low":mean-half,"ci95_high":mean+half,"n":len(vals)})
pd.DataFrame(ci_rows).to_csv(OUT_DIR/"summary_confidence_intervals.csv",index=False)
print("\\n================ TEST RESULTS: MEAN ± SD ================")
for method in results.method.unique():
    sub=results[results.method==method]
    print("\n",method)
    for metric in ["macro_f1","macro_precision","macro_recall","fraud_precision",
                   "fraud_recall","roc_auc","pr_auc"]:
        print(f" {metric:20s}: {sub[metric].mean():.4f} ± {sub[metric].std(ddof=1):.4f}")

paired=[]
for metric in ["macro_f1","macro_precision","macro_recall","fraud_precision","fraud_recall","roc_auc","pr_auc"]:
    wide=results.pivot(index="seed",columns="method",values=metric)
    for a,b in [("ANT_CGNN","CGNN")]:
        stat,p=ttest_rel(wide[a],wide[b],nan_policy="omit")
        diff=wide[a]-wide[b]
        paired.append({"metric":metric,"comparison":f"{a} - {b}",
                       "mean_paired_difference":diff.mean(),"sd_difference":diff.std(ddof=1),
                       "paired_t":stat,"p_value":p})
pd.DataFrame(paired).to_csv(OUT_DIR/"paired_tests.csv",index=False)

report={
 "experiment":"Matched repeated-run comparison of original CGNN and ANT-CGNN",
 "dataset":"Elliptic","label_setting":f"{int(y[labelled].sum())} labelled illicit + {int((y[labelled]==0).sum())} labelled licit",
 "runs":N_RUNS,"seeds":SEEDS,"epochs":EPOCHS,"batch_size":BATCH_SIZE,
 "fanout":FANOUT,"optimizer":"Adam","learning_rate":LR,"weight_decay":WEIGHT_DECAY,
 "loss":"class-weighted CE + 1.0*CSD contrastive loss + 1.0*consistency loss",
 "threshold_selection":"Macro-F1 maximization on validation probabilities only",
 "test_usage":"Final test evaluation only after validation threshold selection",
 "split":"Stratified 10% train, 30% validation, 60% test; fixed split seed 27",
 "device":str(DEVICE),
 "important_note":"This is an implementation-controlled comparison based on the supplied notebooks. It is not automatically a paper-faithful reproduction. Inspect the method equations and report deviations before publication."
}
(OUT_DIR/"experiment_config.json").write_text(json.dumps(report,indent=2))
print("\nSaved all metrics, paired tests, loss history, predictions, checkpoints and config to:",OUT_DIR.resolve())

