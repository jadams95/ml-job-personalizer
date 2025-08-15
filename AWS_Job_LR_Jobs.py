import os
import io
import sys
import json
import math
import re
import logging
import platform
from typing import Dict, Any, List, Tuple

import boto3
from botocore.client import Config

import ray
import spacy
import torch
import torch.nn as nn
import numpy as np

# PDF text extraction
from pdfminer.high_level import extract_text

# ---------------- logging ----------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def log_versions(where="[driver]"):
    try:
        logger.info(f"{where} Python: {sys.version}")
        logger.info(f"{where} Platform: {platform.platform()}")
        logger.info(f"{where} Ray: {ray.__version__}")
        logger.info(f"{where} spaCy: {spacy.__version__}")
        logger.info(f"{where} torch: {torch.__version__}")
        logger.info(f"{where} CUDA available: {torch.cuda.is_available()}")
        logger.info(f"{where} cuDNN: {torch.backends.cudnn.version() if torch.cuda.is_available() else 'N/A'}")
    except Exception as e:
        logger.warning(f"Version logging failed: {e}")

# ---------- AWS S3 helpers ----------
def parse_s3_uri(uri: str) -> Tuple[str, str]:
    assert uri.startswith("s3://"), f"Bad S3 URI: {uri}"
    _, _, rest = uri.partition("s3://")
    bucket, sep, key = rest.partition("/")
    return bucket, (key if sep else "")

def _s3():
    return boto3.client("s3", config=Config(s3={"addressing_style": "virtual"}))

def s3_read_jsonl(uri: str) -> List[Dict[str, Any]]:
    s3 = _s3()
    b, k = parse_s3_uri(uri)
    if not k:
        raise ValueError("s3_read_jsonl expects a full object key (not bucket root).")
    body = s3.get_object(Bucket=b, Key=k)["Body"].read().decode("utf-8")
    return [json.loads(line) for line in body.splitlines() if line.strip()]

def s3_write_jsonl(uri: str, rows: List[Dict[str, Any]]):
    s3 = _s3()
    b, k = parse_s3_uri(uri)
    if not k:
        raise ValueError("s3_write_jsonl expects a full object key (not bucket root).")
    buf = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    s3.put_object(Bucket=b, Key=k, Body=buf.encode("utf-8"))

def s3_read_json_object(uri: str, prefer_key_suffixes=(".json",)) -> Dict[str, Any]:
    s3 = _s3()
    b, k = parse_s3_uri(uri)
    if k:
        body = s3.get_object(Bucket=b, Key=k)["Body"].read().decode("utf-8")
        return json.loads(body)

    page = s3.list_objects_v2(Bucket=b)
    if "Contents" not in page:
        raise FileNotFoundError(f"No objects found in bucket {b}.")
    candidates = [
        o for o in page["Contents"]
        if ("/" not in o["Key"]) and any(o["Key"].lower().endswith(suf) for suf in prefer_key_suffixes)
    ]
    if not candidates:
        root_objs = [o for o in page["Contents"] if "/" not in o["Key"]]
        if not root_objs:
            raise FileNotFoundError(f"No root-level objects found in bucket {b}.")
        candidates = root_objs

    latest = max(candidates, key=lambda o: o["LastModified"])
    body = s3.get_object(Bucket=b, Key=latest["Key"])["Body"].read().decode("utf-8")
    try:
        return json.loads(body)
    except json.JSONDecodeError as e:
        raise ValueError(f"Root object '{latest['Key']}' is not valid JSON: {e}")

# ---------- Resume PDF loader ----------
def s3_read_pdfs(uri: str) -> List[Dict[str, Any]]:
    s3 = _s3()
    b, k = parse_s3_uri(uri)
    resumes: List[Dict[str, Any]] = []

    def _extract_obj(key: str):
        try:
            obj = s3.get_object(Bucket=b, Key=key)
            raw = obj["Body"].read()
            text = extract_text(io.BytesIO(raw)) or ""
            text = text.strip()
            if text:
                resumes.append({"id": key, "text": text})
            else:
                logger.warning(f"Empty text after PDF extraction: s3://{b}/{key}")
        except Exception as e:
            logger.error(f"Failed to read/parse PDF {key}: {e}")

    if k and k.lower().endswith(".pdf"):
        _extract_obj(k)
    else:
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=b, Prefix=k):
            for item in page.get("Contents", []):
                key = item["Key"]
                if key.lower().endswith(".pdf"):
                    _extract_obj(key)

    if not resumes:
        logger.warning(f"No PDFs found or extracted under {uri}")
    return resumes

# ---------- Jobs extraction (now returns id + text) ----------
def extract_job_entries_from_results_blob(blob: Dict[str, Any]) -> List[Dict[str, str]]:
    """
    Returns: [{"job_id": <id>, "text": <best description text>}, ...]
    Pulls from results[*].data[*] and prefers 'job_description', with a fallback synthesized text.
    """
    results = blob.get("results")
    if not isinstance(results, list):
        raise ValueError("JSON blob missing 'results' list.")

    data_list = None
    for item in results:
        if isinstance(item, dict) and isinstance(item.get("data"), list):
            data_list = item["data"]
            break
    if data_list is None:
        raise ValueError("Could not find a 'data' array inside 'results' elements.")

    out: List[Dict[str, str]] = []
    for job in data_list:
        if not isinstance(job, dict):
            continue
        jid = str(job.get("job_id") or "").strip()
        # build the text
        desc = job.get("job_description")
        if isinstance(desc, str) and desc.strip():
            text = desc.strip()
        else:
            title = str(job.get("job_title", "")).strip()
            company = str(job.get("employer_name", "")).strip()
            location = str(job.get("job_location", "") or job.get("job_city", "")).strip()
            highlights = []
            hi = job.get("job_highlights")
            if isinstance(hi, dict):
                for _, v in hi.items():
                    if isinstance(v, list):
                        highlights.extend([str(x) for x in v])
            highlights_text = " ".join(highlights[:20])
            combined = " | ".join(filter(None, [title, company, location, highlights_text]))
            text = combined if combined else json.dumps(job)[:2000]
        out.append({"job_id": jid or "job_unknown", "text": text})
    return out

# ---------- NLP feature extraction ----------
LEX = {
    "openness_pos": {"research","explore","innovative","novel","creative","design","prototype","theory",
                     "art","philosophy","curiosity","learn","experiment","diverse","interdisciplinary","open-source"},
    "conscientiousness_pos": {"organized","deadline","reliable","process","audit","compliance","quality",
                              "documentation","standard","kanban","scrum","sop","accuracy","schedule","plan",
                              "deliver","maintain","uptime","sla","monitor"},
    "extraversion_pos": {"led","presented","evangelized","networked","cross-functional","stakeholder","collaborated",
                         "facilitated","mentored","coached","spoke","community","customer-facing","negotiated","partnered"},
    "agreeableness_pos": {"team","support","helped","guided","inclusive","empathetic","volunteer","service","nonprofit",
                          "donated","resolve","mediate","cooperate","listen"},
    "neuroticism_pos": {"under pressure","stress","burnout","crisis","overwhelmed","anxious","frustrated","conflict","incident"},
    "achievement": {"increased","reduced","improved","optimized","launched","scaled","drove","owned","delivered","achieved",
                    "impact","grew","revenue","profit","roi","cut","performance"}
}
POS_SENT = {"excellent","great","positive","successful","best","award","winner","patent","published"}
NEG_SENT = {"failed","poor","negative","problem","bug","incident","outage"}

ANCHORS = {0:1.000, 1:1.000, 2:1.020, 3:1.125, 4:1.165, 5:1.200}

def tokenize_lower(text: str):
    return re.findall(r"[a-zA-Z][a-zA-Z\-+/#]*", text.lower())

def count_phrases(text: str, vocab: set) -> int:
    t = text.lower()
    toks = tokenize_lower(text)
    single = sum(tok in vocab for tok in toks)
    multi = sum(1 for w in vocab if " " in w and w in t)
    return single + multi

def logistic(x, k=6.0, mid=0.15):
    return 1.0 / (1.0 + math.exp(-k * (x - mid)))

def extract_personality_features(nlp, text: str) -> Dict[str, float]:
    n_tokens = max(len(tokenize_lower(text)), 1)
    feats = {}
    for key in ["openness_pos","conscientiousness_pos","extraversion_pos","agreeableness_pos",
                "neuroticism_pos","achievement"]:
        feats[f"dens_{key}"] = count_phrases(text, LEX[key]) / n_tokens
    doc = nlp(text)
    first_person = sum(1 for t in doc if t.lower_ in {"i","we","my","our"})
    verbs_past   = sum(1 for t in doc if t.tag_ in {"VBD","VBN"})
    verbs_total  = sum(1 for t in doc if t.pos_ == "VERB")
    feats["ratio_first_person"] = first_person / n_tokens
    feats["ratio_past_tense"]   = verbs_past / max(verbs_total, 1)
    feats["sent_pos"] = count_phrases(text, POS_SENT) / n_tokens
    feats["sent_neg"] = count_phrases(text, NEG_SENT) / n_tokens
    return feats

def score_big_five(feats: Dict[str, float]) -> Dict[str, float]:
    O  = logistic( 1.2*feats["dens_openness_pos"])
    C  = logistic( 1.1*feats["dens_conscientiousness_pos"] + 0.6*feats["dens_achievement"])
    E  = logistic( 1.1*feats["dens_extraversion_pos"] + 0.3*feats["ratio_first_person"])
    A  = logistic( 1.1*feats["dens_agreeableness_pos"])
    ES = logistic( 0.8*feats["sent_pos"] - 1.2*feats["dens_neuroticism_pos"] - 0.6*feats["sent_neg"], k=8, mid=0.05)
    return {"Openness":O, "Conscientiousness":C, "Extraversion":E, "Agreeableness":A, "Emotional_Stability":ES}

def favorable_count(traits: Dict[str, float], thr=0.60) -> int:
    return sum(v >= thr for v in traits.values())

def smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t*t*(3-2*t)

def anchored_multiplier(count: int) -> float:
    if count <= 0: return ANCHORS[0]
    if count >= 5: return ANCHORS[5]
    lo = math.floor(count); hi = lo + 1
    t = (count - lo) / (hi - lo)
    return ANCHORS[lo] + (ANCHORS[hi]-ANCHORS[lo]) * smoothstep(t)

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a)+1e-8) / (np.linalg.norm(b)+1e-8))

# ---------- Ray actor for spaCy ----------
@ray.remote
class NlpWorker:
    def __init__(self, model="en_core_web_md"):
        self.nlp = spacy.load(model)
        log_versions("[worker]")
    def embed(self, text: str):
        return self.nlp(text).vector
    def personality(self, text: str):
        feats = extract_personality_features(self.nlp, text)
        return score_big_five(feats)

# ---------- Ray task (now receives job_id) ----------
@ray.remote
def score_resume(resume: Dict[str, Any], job_id: str, jd_vec: np.ndarray) -> Dict[str, Any]:
    nlp = spacy.load("en_core_web_md")  # load per task (or pass through actor)
    text = (resume.get("text") or "").strip()
    rid  = resume.get("id", "unknown")

    if not text:
        return {"resume_id": rid, "job_id": job_id, "error": "empty_text_after_extraction"}

    traits = score_big_five(extract_personality_features(nlp, text))
    fav = favorable_count(traits)
    mult = anchored_multiplier(fav)
    vec = nlp(text).vector
    role = cosine(vec, jd_vec)
    ach  = role
    cult = role * 0.95
    base = 0.60*role + 0.25*ach + 0.15*cult
    final = base * mult

    return {
        "resume_id": rid,
        "job_id": job_id,  # ← the correct job id from the listing
        "traits": traits,
        "favorable_count": fav,
        "multiplier": round(mult, 3),
        "role_match": round(role, 3),
        "achievements_match": round(ach, 3),
        "culture_match": round(cult, 3),
        "base_score": round(base, 3),
        "final_score": round(final, 3),
        "compatibility_pct": round(final / 1.200, 3)
    }

# ---------- Tiny PyTorch regression ----------
class LinReg(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Linear(1, 1)
    def forward(self, x):
        return self.w(x)

# ---------- main ----------
def main():
    ray.init(log_to_driver=True)
    log_versions("[driver]")

    # Env vars
    resumes_s3 = os.environ.get("RESUMES_S3")
    jobs_s3    = os.environ.get("JOBS_S3")
    output_s3  = os.environ.get("OUTPUT_S3")
    if not resumes_s3 or not jobs_s3 or not output_s3:
        raise RuntimeError("Set RESUMES_S3, JOBS_S3, OUTPUT_S3 environment variables.")

    # Load resumes (JSONL or PDFs)
    if resumes_s3.lower().endswith(".jsonl"):
        logger.info(f"Loading resumes from JSONL: {resumes_s3}")
        resumes = s3_read_jsonl(resumes_s3)
    else:
        logger.info(f"Loading resumes from PDFs under: {resumes_s3}")
        resumes = s3_read_pdfs(resumes_s3)
    if not resumes:
        raise ValueError("No resumes loaded. Confirm RESUMES_S3 points to a JSONL file or a PDF prefix.")

    # Load job entries (job_id + text)
    logger.info(f"Loading jobs JSON from: {jobs_s3}")
    jobs_blob = s3_read_json_object(jobs_s3)
    job_entries = extract_job_entries_from_results_blob(jobs_blob)
    if not job_entries:
        raise ValueError("No job entries found in the provided JSON.")

    nlp = spacy.load("en_core_web_md")

    # Score every resume against each job (cartesian). If you only want first job, slice: job_entries[:1]
    all_results: List[Dict[str, Any]] = []
    for job in job_entries:
        job_id = job["job_id"]
        jd_text = job["text"]
        jd_vec = nlp(jd_text).vector

        futures = [score_resume.remote(r, job_id, jd_vec) for r in resumes]
        job_results = ray.get(futures)
        all_results.extend(job_results)

    # Filter out successful rows for regression
    ok_results = [r for r in all_results if "final_score" in r]
    if len(ok_results) >= 2:
        X = torch.tensor([[r["favorable_count"]] for r in ok_results], dtype=torch.float32)
        y = torch.tensor([[r["final_score"]] for r in ok_results], dtype=torch.float32)
        model = LinReg()
        opt = torch.optim.Adam(model.parameters(), lr=0.05)
        for _ in range(200):
            pred = model(X)
            loss = nn.functional.mse_loss(pred, y)
            opt.zero_grad(); loss.backward(); opt.step()
        w = model.w.weight.item(); b = model.w.bias.item()
        for r in all_results:
            r["regression_pred"] = round(float(w*r["favorable_count"] + b), 3) if "final_score" in r else None
    else:
        for r in all_results:
            r["regression_pred"] = r.get("final_score")

    s3_write_jsonl(output_s3, all_results)
    logger.info(f"Wrote {len(all_results)} rows to {output_s3}")

# ---------- entry ----------
if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        tb = traceback.format_exc()
        logger.error("FATAL ERROR:\n" + tb)
        out = os.environ.get("OUTPUT_S3")
        if out and out.startswith("s3://"):
            try:
                b, k = parse_s3_uri(out)
                prefix = k.rsplit("/", 1)[0] if "/" in k else ""
                err_key = f"{prefix}/failure_reason_debug.txt" if prefix else "failure_reason_debug.txt"
                _s3().put_object(Bucket=b, Key=err_key, Body=tb.encode())
                logger.info(f"Wrote failure_reason_debug.txt to s3://{b}/{err_key}")
            except Exception as e2:
                logger.warning(f"Could not write debug failure to S3: {e2}")
        raise
