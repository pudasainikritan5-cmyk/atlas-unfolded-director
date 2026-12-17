import difflib, os, re, subprocess, wave
import numpy as np

BAD_END = {"a", "an", "the", "in", "on", "at", "to", "of", "for", "by", "with", "between", "and", "or", "is", "so", "if", "up", "as", "into"}

def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())

def voice_duration(voice_wav):
    with wave.open(voice_wav, "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())

def tokenize_with_glossary(text, glossary):
    # Treat multi-word glossary names as ONE atomic token so they can never be split (D2/F4).
    raw_words = text.split()
    sorted_g = sorted([g.strip() for g in glossary if g.strip()], key=lambda x: len(x.split()), reverse=True)
    tokens, i = [], 0
    while i < len(raw_words):
        matched = False
        for g in sorted_g:
            gw = g.split()
            if i + len(gw) <= len(raw_words):
                cand = [norm(raw_words[i + k]) for k in range(len(gw))]
                if cand == [norm(x) for x in gw]:
                    # Preserve trailing punctuation on last word
                    trail = re.sub(r"^[A-Za-z0-9'\-]+", "", raw_words[i + len(gw) - 1])
                    tokens.append(g + trail)
                    i += len(gw)
                    matched = True
                    break
        if not matched:
            tokens.append(raw_words[i])
            i += 1
    return tokens

def align_script_words(voice_wav, script_text, glossary, work_dir):
    v16 = os.path.join(work_dir, "v16.wav")
    subprocess.run(["ffmpeg", "-y", "-i", voice_wav, "-ar", "16000", "-ac", "1", v16],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    with wave.open(v16, "rb") as wf:
        a16 = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float32) / 32768.0
    from faster_whisper import WhisperModel
    segs, _ = WhisperModel("base.en", device="cpu", compute_type="int8").transcribe(a16, word_timestamps=True)
    stt = [{"w": w.word.strip(), "s": float(w.start), "e": float(w.end)} for s in segs for w in (s.words or [])]
    tokens = tokenize_with_glossary(script_text, glossary)
    return map_tokens_to_stt(tokens, stt, voice_duration(voice_wav))

def map_tokens_to_stt(tokens, stt, v_dur):
    # Expand atomic tokens only for SequenceMatcher timing lookup, never alter display text
    flat_norm, tok_spans = [], []
    for tok in tokens:
        parts = [norm(p) for p in tok.split() if norm(p)]
        if not parts:
            parts = [norm(tok)]
        tok_spans.append((len(flat_norm), len(flat_norm) + len(parts)))
        flat_norm.extend(parts)
    sm = difflib.SequenceMatcher(None, flat_norm, [norm(x["w"]) for x in stt])
    flat_t = [None] * len(flat_norm)
    for b in sm.get_matching_blocks():
        for k in range(b.size):
            flat_t[b.a + k] = (stt[b.b + k]["s"], stt[b.b + k]["e"])
    for i in range(len(flat_t)):
        if flat_t[i] is None:
            ps = flat_t[i - 1][1] if i > 0 and flat_t[i - 1] else 0.0
            j = i + 1
            while j < len(flat_t) and flat_t[j] is None:
                j += 1
            nt = flat_t[j][0] if j < len(flat_t) else v_dur
            dt = max(0.08, (nt - ps) / max(1, j - i))
            flat_t[i] = (ps, min(v_dur, ps + dt))
    out = []
    for tok, (a, b) in zip(tokens, tok_spans):
        out.append({"w": tok, "s": round(flat_t[a][0], 3), "e": round(flat_t[b - 1][1], 3)})
    return out

def chunk_captions(words, max_chars=20, max_hold=0.98):
    # D3: break at punctuation & phrase boundaries, never split glossary token, never end on article/prep
    chunks, i = [], 0
    while i < len(words):
        # Stop at punctuation if found within 1..4 tokens
        best_j = i + 1
        for j in range(i + 1, min(i + 4, len(words)) + 1):
            txt = " ".join(w["w"] for w in words[i:j])
            dur = words[j - 1]["e"] - words[i]["s"]
            has_punct = bool(re.search(r"[,.;:!?—]$", words[j - 1]["w"]))
            if len(txt) <= max_chars and dur <= max_hold:
                last_ok = (j == len(words)) or (norm(words[j - 1]["w"]) not in BAD_END)
                if last_ok:
                    best_j = j
                if has_punct and j >= i + 1:
                    best_j = j
                    break
            elif j == i + 1:
                best_j = j
                break
            else:
                break
        chunks.append({
            "t": " ".join(w["w"] for w in words[i:best_j]),
            "s": words[i]["s"],
            "e": min(words[best_j - 1]["e"], words[i]["s"] + max_hold),
        })
        i = best_j
    return chunks
