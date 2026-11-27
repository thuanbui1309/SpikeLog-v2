"""Data preprocessing pipeline for SpikeLog-v2.

Preserves per-session labels for pairwise supervised training and emits
train_normal.pkl / train_anomaly.pkl / test.pkl (train_anomaly = known-anomaly set).
Flow: raw log -> Drain parse -> session grouping -> label extraction -> split -> pkl.
"""

import os
import re
import json
import pickle

import numpy as np
import pandas as pd
from collections import defaultdict
from tqdm import tqdm


def prepare_dataset(config: dict, project_root: str):
    """Full data preparation pipeline; set dataset.logadempirical_dir to use
    LogADEmpirical pre-parsed CSVs, otherwise raw logs are parsed with Drain."""
    ds_cfg = config["dataset"]
    data_cfg = config["data"]
    dataset = ds_cfg["name"]

    raw_dir = os.path.join(project_root, data_cfg["raw_dir"], dataset)
    output_dir = os.path.join(project_root, data_cfg["output_dir"], dataset)
    os.makedirs(output_dir, exist_ok=True)

    log_file = ds_cfg["log_file"]
    log_format = ds_cfg["log_format"]

    sample_lines = ds_cfg.get("sample_lines")
    if sample_lines:
        actual_log_file = f"{os.path.splitext(log_file)[0]}_{sample_lines // 10 ** 6}M{os.path.splitext(log_file)[1]}"
    else:
        actual_log_file = log_file

    structured_file = os.path.join(output_dir, actual_log_file + "_structured.csv")
    templates_file = os.path.join(output_dir, actual_log_file + "_templates.csv")

    logad_dir = ds_cfg.get("logadempirical_dir")
    if logad_dir:
        logad_dir = os.path.join(project_root, logad_dir)
        imported = os.path.exists(structured_file) and os.path.exists(templates_file)
        if dataset == "hdfs":
            imported = imported and os.path.exists(os.path.join(raw_dir, "anomaly_label.csv"))
        if not imported:
            print("[1/4] Using LogADEmpirical pre-parsed data...")
            _import_logadempirical(logad_dir, structured_file, templates_file, ds_cfg, raw_dir=raw_dir)
        else:
            print("[1/4] Structured log already exists, skipping.")
    else:
        if not os.path.exists(structured_file):
            print("[1/4] Parsing raw logs with Drain...")
            _run_drain_parser(raw_dir, output_dir, log_file, log_format, ds_cfg)
        else:
            print("[1/4] Structured log already exists, skipping.")

    mapping_file = os.path.join(output_dir, "log_templates.json")
    if not os.path.exists(mapping_file):
        print("[2/4] Creating event template mapping...")
        _create_mapping(templates_file, mapping_file)
    else:
        print("[2/4] Template mapping already exists.")

    # BGL/TDB (chronological + window): split raw lines first, then window each partition.
    # HDFS (block_id + shuffle): window all sessions, then split.
    train_normal_file = os.path.join(output_dir, "train_normal.pkl")
    if not all(os.path.exists(os.path.join(output_dir, name))
               for name in ("train_normal.pkl", "train_anomaly.pkl", "test.pkl")):
        split_method = data_cfg.get("split_method", "shuffle")
        session_type = ds_cfg.get("session_type", "block_id")

        if split_method == "chronological" and session_type in ("fixed_window", "sliding_window"):
            print("[3/4] Splitting raw data chronologically, then windowing each partition...")
            _chronological_split_then_window(
                structured_file, mapping_file, output_dir, raw_dir, ds_cfg, data_cfg)
        else:
            sessions_file = os.path.join(output_dir, "sessions.pkl")
            if not os.path.exists(sessions_file):
                print("[3/4] Grouping logs into labeled sessions...")
                _create_labeled_sessions(structured_file, mapping_file, sessions_file, raw_dir, ds_cfg)
            else:
                print("[3/4] Sessions already exist.")
            print("[4/4] Splitting train/test...")
            _split_train_test(sessions_file, output_dir, data_cfg)
    else:
        print("[3-4] Train/test split already exists.")

    template_text_file = os.path.join(output_dir, "templates_text.json")
    if not os.path.exists(template_text_file):
        print("[+] Saving template text for embedding generation...")
        _save_template_texts(templates_file, mapping_file, template_text_file)
    else:
        print("[+] Template texts already saved.")

    print(f"\n[✓] Dataset prepared in {output_dir}")


def _run_drain_parser(input_dir, output_dir, log_file, log_format, ds_cfg):
    try:
        from logparser import Drain
    except ImportError:
        raise ImportError("logparser not found. Install: pip install logparser3")

    sample_lines = ds_cfg.get("sample_lines")
    actual_log_file = log_file
    if sample_lines:
        sampled_name = f"{os.path.splitext(log_file)[0]}_{sample_lines // 10 ** 6}M{os.path.splitext(log_file)[1]}"
        sampled_path = os.path.join(input_dir, sampled_name)
        if not os.path.exists(sampled_path):
            print(f"  Sampling first {sample_lines:,} lines from {log_file}...")
            with open(os.path.join(input_dir, log_file), 'r', errors='ignore') as fin, \
                 open(sampled_path, 'w', encoding='utf-8') as fout:
                for i, line in enumerate(fin):
                    if i >= sample_lines:
                        break
                    fout.write(line)
        actual_log_file = sampled_name
    # No else: builtins.open is patched below so Drain reads with errors='ignore'.

    parser = Drain.LogParser(
        log_format, indir=input_dir, outdir=output_dir,
        depth=ds_cfg.get("drain_depth", 5),
        st=ds_cfg.get("drain_st", 0.5),
        rex=ds_cfg.get("drain_regex", []),
        keep_para=False,
        maxChild=ds_cfg.get("drain_max_child", 100)
    )

    # Patch builtins.open: Drain reads with errors='ignore' to tolerate non-UTF-8 bytes.
    import builtins
    _orig_open = builtins.open
    def _open_ignore_errors(file, mode='r', **kwargs):
        if 'b' not in str(mode) and 'r' in str(mode):
            kwargs.setdefault('errors', 'ignore')
        return _orig_open(file, mode, **kwargs)
    builtins.open = _open_ignore_errors
    try:
        parser.parse(actual_log_file)
    finally:
        builtins.open = _orig_open


def _import_logadempirical(logad_dir, structured_file, templates_file, ds_cfg, raw_dir=None):
    """Import pre-parsed LogADEmpirical data (zenodo/8115559) for exact event/label
    parity with the SpikeLog paper; samples first N lines when sample_lines is set."""
    import shutil

    dataset = ds_cfg["name"]
    logad_name = {"hdfs": "HDFS", "bgl": "BGL", "thunderbird": "Thunderbird", "spirit": "Spirit"}
    logad_dataset_dir = os.path.join(logad_dir, logad_name.get(dataset, dataset))

    log_base = ds_cfg["log_file"].replace(".log", "")
    src_structured = os.path.join(logad_dataset_dir, f"{log_base}.log_structured.csv")
    src_templates = os.path.join(logad_dataset_dir, f"{log_base}.log_templates.csv")

    if not os.path.exists(src_structured):
        raise FileNotFoundError(
            f"LogADEmpirical structured CSV not found: {src_structured}\n"
            f"Download from https://zenodo.org/record/8115559")

    if not os.path.exists(src_templates):
        raise FileNotFoundError(f"Missing LogADEmpirical templates: {src_templates}")
    if dataset == "hdfs" and not os.path.exists(os.path.join(logad_dataset_dir, "anomaly_label.csv")):
        raise FileNotFoundError("Missing HDFS anomaly_label.csv")

    # Publish the structured CSV only once import finishes; an interrupted copy
    # must never be mistaken for a complete input on the next setup invocation.
    partial = structured_file + ".part"
    sample_lines = ds_cfg.get("sample_lines")
    if sample_lines:
        print(f"  Sampling first {sample_lines:,} lines from LogADEmpirical {log_base}...")
        n_written = 0
        with open(src_structured, 'r', errors='ignore') as fin, \
             open(partial, 'w', encoding='utf-8') as fout:
            fout.write(fin.readline())
            for i, line in enumerate(fin):
                if i >= sample_lines:
                    break
                fout.write(line)
                n_written += 1
        print(f"  Wrote {n_written:,} lines to {os.path.basename(structured_file)}")
    else:
        print(f"  Copying LogADEmpirical structured CSV ({os.path.basename(src_structured)})...")
        shutil.copy2(src_structured, partial)

    shutil.copy2(src_templates, templates_file + ".part")
    os.replace(templates_file + ".part", templates_file)
    if dataset == "hdfs" and raw_dir:
        src_labels = os.path.join(logad_dataset_dir, "anomaly_label.csv")
        dst_labels = os.path.join(raw_dir, "anomaly_label.csv")
        os.makedirs(raw_dir, exist_ok=True)
        shutil.copy2(src_labels, dst_labels + ".part")
        os.replace(dst_labels + ".part", dst_labels)
    os.replace(partial, structured_file)


def _create_mapping(templates_file, mapping_file):
    log_temp = pd.read_csv(templates_file)
    if "Occurrences" in log_temp.columns:
        log_temp.sort_values(by=["Occurrences"], ascending=False, inplace=True)
    log_temp_dict = {event: idx + 1 for idx, event in enumerate(log_temp["EventId"])}
    with open(mapping_file, "w") as f:
        json.dump(log_temp_dict, f)
    print(f"  Found {len(log_temp_dict)} event templates")


def _create_labeled_sessions(structured_file, mapping_file, sessions_file, raw_dir, ds_cfg):
    """Group logs into sessions and assign binary labels (0=normal, 1=anomaly)."""
    df = pd.read_csv(structured_file, engine="c", na_filter=False, memory_map=True,
                     dtype={"Date": object, "Time": object})

    with open(mapping_file, "r") as f:
        event_num = json.load(f)

    df["EventIdx"] = df["EventId"].apply(lambda x: event_num.get(x, 0))

    session_type = ds_cfg.get("session_type", "block_id")
    anomaly_labels = ds_cfg.get("anomaly_labels", "per_line")

    if session_type == "block_id":
        sessions = _sessions_block_id(df, raw_dir, ds_cfg)
    elif session_type in ("sliding_window", "fixed_window"):
        sessions = _sessions_window(df, ds_cfg)
    else:
        raise ValueError(f"Unknown session_type: {session_type}")

    print(f"  Total sessions: {len(sessions)}")
    n_anomaly = sum(1 for s in sessions if s[1] == 1)
    print(f"  Normal: {len(sessions) - n_anomaly}, Anomaly: {n_anomaly}")

    with open(sessions_file, "wb") as f:
        pickle.dump(sessions, f)


def _sessions_block_id(df, raw_dir, ds_cfg):
    """HDFS: group by BlockId from Content, label from anomaly_label.csv."""
    data_dict = defaultdict(list)
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Grouping by BlockId"):
        blk_ids = re.findall(r'(blk_-?\d+)', str(row['Content']))
        for blk_id in set(blk_ids):
            data_dict[blk_id].append(int(row["EventIdx"]))

    label_file = os.path.join(raw_dir, ds_cfg.get("label_file", "anomaly_label.csv"))
    label_dict = {}
    if os.path.exists(label_file):
        blk_df = pd.read_csv(label_file)
        for _, row in blk_df.iterrows():
            label_dict[row["BlockId"]] = 1 if str(row["Label"]).strip() == "Anomaly" else 0

    max_events = ds_cfg.get("max_session_events")
    sessions = []
    for blk_id, seq in data_dict.items():
        if blk_id not in label_dict:
            continue  # keep only blocks with known labels (matches reference)
        label = label_dict[blk_id]
        if max_events and len(seq) > max_events:
            seq = seq[-max_events:]  # keep last N events (matching SpikeLog)
        sessions.append((seq, label))
    return sessions


def _sessions_window(df, ds_cfg):
    """BGL/Thunderbird: sliding window sessions with per-line labels."""
    timestamps = _parse_timestamps(df)
    df = df.copy()
    df["_ts"] = timestamps
    df["_is_anomaly"] = df["Label"].apply(lambda x: 0 if str(x).strip() == "-" else 1)

    session_type = ds_cfg.get("session_type", "sliding_window")
    if session_type == "fixed_window":
        window_size = ds_cfg.get("fixed_window_size", 100)
        step_size = ds_cfg.get("fixed_step_size", 100)
        sessions = []
        for start in range(0, len(df), step_size):
            end = min(start + window_size, len(df))
            window = df.iloc[start:end]
            seq = window["EventIdx"].tolist()
            label = 1 if window["_is_anomaly"].sum() > 0 else 0
            sessions.append((seq, label))
        return sessions

    window_min = ds_cfg.get("window_size_minutes", 5)
    step_min = ds_cfg.get("step_size_minutes", 5)
    window_ns = int(window_min * 60 * 1e9)
    step_ns = int(step_min * 60 * 1e9)

    # Sort once, searchsorted per window — O(n log n) vs O(n_windows × n).
    df = df.sort_values("_ts").reset_index(drop=True)
    ts_ns = df["_ts"].values.astype("int64")
    event_idx = df["EventIdx"].values
    is_anomaly = df["_is_anomaly"].values

    start_ns = int(ts_ns[0])
    end_ns = int(ts_ns[-1])
    total_windows = (end_ns - start_ns) // step_ns + 1

    sessions = []
    t = start_ns
    with tqdm(total=total_windows, desc="Sliding window sessions") as pbar:
        while t < end_ns:
            lo = np.searchsorted(ts_ns, t, side="left")
            hi = np.searchsorted(ts_ns, t + window_ns, side="left")
            if lo < hi:
                seq = event_idx[lo:hi].tolist()
                label = 1 if is_anomaly[lo:hi].sum() > 0 else 0
                sessions.append((seq, label))
            t += step_ns
            pbar.update(1)
    return sessions


def _parse_timestamps(df):
    """Try multiple strategies to parse timestamps."""
    # BGL: Time column 'YYYY-MM-DD-HH.MM.SS.ffffff'
    if "Time" in df.columns:
        try:
            ts = pd.to_datetime(df["Time"], format="%Y-%m-%d-%H.%M.%S.%f", errors="coerce")
            if ts.notna().sum() > len(ts) * 0.5:
                return ts
        except Exception:
            pass

    # Thunderbird: Date + Time combined
    if "Date" in df.columns and "Time" in df.columns:
        try:
            ts = pd.to_datetime(df["Date"].astype(str) + " " + df["Time"].astype(str),
                                errors="coerce", format="mixed")
            if ts.notna().sum() > len(ts) * 0.5:
                return ts
        except Exception:
            pass

    print("  Warning: could not parse timestamps, using row-index windowing")
    return pd.to_datetime(pd.RangeIndex(len(df)), unit="s")


def _chronological_split_then_window(structured_file, mapping_file, output_dir, raw_dir, ds_cfg, data_cfg):
    """BGL/TDB: split raw structured CSV chronologically, then window each partition
    (matches reference SpikeLog data_process.py: window each split separately)."""
    df = pd.read_csv(structured_file, engine="c", na_filter=False, memory_map=True,
                     dtype={"Date": object, "Time": object})

    with open(mapping_file, "r") as f:
        event_num = json.load(f)

    df["EventIdx"] = df["EventId"].apply(lambda x: event_num.get(x, 0))
    df["_is_anomaly"] = df["Label"].apply(lambda x: 0 if str(x).strip() == "-" else 1)

    train_ratio = data_cfg.get("train_ratio", 0.8)
    n_train = int(len(df) * train_ratio)
    print(f"  Raw lines: {len(df)}, train split at line {n_train}")

    df_train = df.iloc[:n_train]
    df_test = df.iloc[n_train:].reset_index(drop=True)

    window_size = ds_cfg.get("fixed_window_size", 100)
    step_size = ds_cfg.get("fixed_step_size", 100)

    def _window_partition(part_df):
        sessions = []
        for start in range(0, len(part_df), step_size):
            end = min(start + window_size, len(part_df))
            window = part_df.iloc[start:end]
            seq = window["EventIdx"].tolist()
            label = 1 if window["_is_anomaly"].sum() > 0 else 0
            sessions.append((seq, label))
        return sessions

    train_sessions = _window_partition(df_train)
    test_sessions = _window_partition(df_test)

    train_normal = [seq for seq, label in train_sessions if label == 0]
    train_anomaly = [seq for seq, label in train_sessions if label == 1]
    test = [(seq, label) for seq, label in test_sessions]

    print(f"  train_normal: {len(train_normal)}")
    print(f"  train_anomaly: {len(train_anomaly)}")
    print(f"  test: {len(test)} ({sum(1 for _, l in test if l == 1)} anomalous)")

    with open(os.path.join(output_dir, "train_normal.pkl"), "wb") as f:
        pickle.dump(train_normal, f)
    with open(os.path.join(output_dir, "train_anomaly.pkl"), "wb") as f:
        pickle.dump(train_anomaly, f)
    with open(os.path.join(output_dir, "test.pkl"), "wb") as f:
        pickle.dump(test, f)


def _split_train_test(sessions_file, output_dir, data_cfg):
    """Split sessions into train_normal, train_anomaly, test (SpikeLog TKDE 2024).

    Modes: shuffle (HDFS) or chronological (BGL/TDB); train holds both classes,
    test is the remaining split."""
    with open(sessions_file, "rb") as f:
        sessions = pickle.load(f)

    split_method = data_cfg.get("split_method", "shuffle")
    train_ratio = data_cfg.get("train_ratio", 0.8)

    if split_method == "shuffle":
        # HDFS: shuffle all sessions before splitting.
        rng = np.random.RandomState(42)
        indices = rng.permutation(len(sessions)).tolist()
        sessions = [sessions[i] for i in indices]

    n_train = int(len(sessions) * train_ratio)
    train_sessions = sessions[:n_train]
    test_sessions = sessions[n_train:]

    train_normal = [seq for seq, label in train_sessions if label == 0]
    train_anomaly = [seq for seq, label in train_sessions if label == 1]

    test = [(seq, label) for seq, label in test_sessions]

    print(f"  split_method: {split_method}")
    print(f"  train_normal: {len(train_normal)}")
    print(f"  train_anomaly: {len(train_anomaly)}")
    print(f"  test: {len(test)} ({sum(1 for _, l in test if l == 1)} anomalous)")

    with open(os.path.join(output_dir, "train_normal.pkl"), "wb") as f:
        pickle.dump(train_normal, f)
    with open(os.path.join(output_dir, "train_anomaly.pkl"), "wb") as f:
        pickle.dump(train_anomaly, f)
    with open(os.path.join(output_dir, "test.pkl"), "wb") as f:
        pickle.dump(test, f)


def _save_template_texts(templates_file, mapping_file, template_text_file):
    """Save EventIdx → EventTemplate text mapping for Word2Vec embedding."""
    with open(mapping_file, "r") as f:
        event_id_to_idx = json.load(f)

    templates_df = pd.read_csv(templates_file)
    idx_to_template = {}
    for _, row in templates_df.iterrows():
        event_id = row["EventId"]
        template_text = str(row.get("EventTemplate", row.get("EventId", "")))
        idx = event_id_to_idx.get(event_id)
        if idx is not None:
            idx_to_template[idx] = template_text

    with open(template_text_file, "w") as f:
        json.dump(idx_to_template, f)
    print(f"  Saved {len(idx_to_template)} template texts")
