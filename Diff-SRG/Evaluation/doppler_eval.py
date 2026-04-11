import os
import numpy as np
import pickle
import argparse
import glob
from collections import Counter
import json
import re

import torch
from torchvision import models


def compute_accuracy(y_true, y_pred):
    if len(y_true) == 0:
        return 0.0
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return float(np.mean(y_true == y_pred))


def wilson_interval_95(k, n):
    if n <= 0:
        return (0.0, 0.0)
    z = 1.96
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) / n) + ((z * z) / (4.0 * n * n))) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return (lo, hi)

def get_action_map():
    action_map = {"177": 1}
    s1 = {str(i): j for i, j in [(4, 6), (5, 5), (6, 4), (7, 3), (8, 4)]}
    s2 = {str(i): j for i, j in [(9, 4), (10, 4), (12, 2), (13, 2), (14, 6), (15, 6)]}
    s3 = {str(i): j for i, j in [(20, 7), (21, 7), (22, 7), (23, 7), (24, 5), (25, 2), (27, 6), (29, 6), (30, 2)]}
    s4 = {str(i): j for i, j in [(36, 4)]}
    s5 = {str(i): j for i, j in [(48, 1), (49, 1), (50, 1), (51, 1), (52, 2), (53, 3)]}
    s6 = {str(i): j for i, j in [(66, 2)]}
    s7 = {str(i): j for i, j in [(158, 5), (159, 5), (160, 4), (161, 6), (162, 2), (163, 2), (164, 1), (166, 2), (168, 6)]}
    s9 = {str(i): j for i, j in [(181, 6), (182, 6)]}
    s10 = {str(i): j for i, j in [(235, 5), (236, 5)]}
    for s in [s1, s2, s3, s4, s5, s6, s7, s9, s10]:
        action_map.update(s)
    return action_map


def get_action_map_from_filemeta(data_path):
    filemeta_path = os.path.join(data_path, "filemeta.json")
    if not os.path.exists(filemeta_path):
        return None

    with open(filemeta_path, "r") as f:
        filemeta = json.load(f)

    action_map = {}
    for seq_id, meta in filemeta.items():
        if isinstance(meta, dict) and "Activity" in meta:
            action_map[str(seq_id)] = str(meta["Activity"])
    return action_map


def get_torch_vgg_action_map():
    action_map = {}
    s1 = {str(i): j for i, j in [(4, 6), (5, 5), (6, 4), (7, 3), (8, 4)]}
    action_map.update(s1)
    s2 = {str(i): j for i, j in [(9, 3), (10, 3), (12, 5), (13, 5), (14, 1), (15, 1)]}
    action_map.update(s2)
    s3 = {str(i): j for i, j in [(19, 3), (20, 2), (21, 2), (22, 2), (23, 2), (24, 4), (25, 5), (27, 1), (29, 1), (30, 5)]}
    action_map.update(s3)
    s4 = {str(i): j for i, j in [(36, 4)]}
    action_map.update(s4)
    s5 = {str(i): j for i, j in [(48, 1), (49, 1), (50, 1), (51, 1), (52, 2), (53, 3)]}
    action_map.update(s5)
    s6 = {str(i): j for i, j in [(66, 2)]}
    action_map.update(s6)
    s7 = {str(i): j for i, j in [(158, 5), (159, 5), (160, 4), (161, 6), (162, 2), (163, 2), (164, 1), (166, 2), (168, 6)]}
    action_map.update(s7)
    s9 = {str(i): j for i, j in [(181, 6), (182, 6)]}
    action_map.update(s9)
    action_map["177"] = 6
    action_map["235"] = 5
    action_map["236"] = 5
    return action_map


def finalize_torch_vgg_input(x):
    x_min = x.min(axis=(1, 2), keepdims=True)
    x_max = x.max(axis=(1, 2), keepdims=True)
    x = (x - x_min) / (x_max - x_min + 1e-8)
    t = torch.from_numpy(x).float().unsqueeze(1)
    return t.repeat(1, 3, 1, 1)


def evaluate_torch_vgg_classifier(data_path, classifier_pth):
    print(f"Using torch classifier checkpoint: {classifier_pth}")
    action_map = get_torch_vgg_action_map()

    model = models.vgg16(pretrained=False)
    model.classifier[6] = torch.nn.Linear(4096, 12)

    try:
        state_dict = torch.load(classifier_pth, map_location="cpu")
    except RuntimeError as e:
        if "maximum supported version" in str(e):
            raise RuntimeError(
                "This checkpoint was saved by a newer PyTorch than current env (torch=="
                f"{torch.__version__}). Please run with torch>=1.6 or upgrade vid2dop torch."
            )
        raise

    model.load_state_dict(state_dict)
    model.eval()

    y_gt_all = []
    y_pred_all = []
    participants = sorted([
        d for d in os.listdir(data_path)
        if d.startswith("subject") and os.path.isdir(os.path.join(data_path, d))
    ])

    for participant in participants:
        p_path = os.path.join(data_path, participant)
        gt_files = glob.glob(os.path.join(p_path, "gt_seq*_raw.npy"))

        for gf in gt_files:
            seq_id = os.path.basename(gf).replace("gt_seq_", "").replace("_raw.npy", "")
            if seq_id not in action_map:
                continue

            y_label = int(action_map[seq_id])
            data = np.load(gf)
            if data.ndim != 3:
                continue

            data = data[:, :, :72].astype("float32")
            x = finalize_torch_vgg_input(data)

            with torch.no_grad():
                logits = model(x)
                preds = torch.argmax(logits, dim=1).cpu().numpy()

            y_pred_all.extend(preds.tolist())
            y_gt_all.extend([y_label] * len(preds))

    if len(y_gt_all) == 0:
        raise ValueError("No valid samples found for torch VGG classifier evaluation.")

    acc = np.round(100 * compute_accuracy(y_gt_all, y_pred_all), 2)
    print("Torch VGG - Accuracy:", acc, "%")

    class_total = Counter(y_gt_all)
    class_correct = Counter()
    for gt, pred in zip(y_gt_all, y_pred_all):
        if gt == pred:
            class_correct[gt] += 1

    print("Per-class results (torch labels):")
    for cls_name in sorted(class_total.keys()):
        total = class_total[cls_name]
        correct = class_correct.get(cls_name, 0)
        cls_acc = 100.0 * correct / total if total > 0 else 0.0
        print(f"  {cls_name}: samples={total}, correct={correct}, acc={cls_acc:.2f}%")


def evaluate_torch_vgg_on_predictions(pred_root, classifier_pth, data_path=None, only_subject=None):
    print(f"Using torch classifier checkpoint: {classifier_pth}")
    print(f"Evaluating prediction files under: {pred_root}")
    if only_subject is not None:
        print(f"Filtering predictions to subject{only_subject} only (exact/prefix-compatible)")

    action_map = get_torch_vgg_action_map()
    model = models.vgg16(pretrained=False)
    model.classifier[6] = torch.nn.Linear(4096, 12)

    try:
        state_dict = torch.load(classifier_pth, map_location="cpu")
    except RuntimeError as e:
        if "maximum supported version" in str(e):
            raise RuntimeError(
                "This checkpoint was saved by a newer PyTorch than current env (torch=="
                f"{torch.__version__}). Please run with torch>=1.6 or upgrade vid2dop torch."
            )
        raise

    model.load_state_dict(state_dict)
    model.eval()

    pred_files = sorted(glob.glob(os.path.join(pred_root, "**", "*_pred.npy"), recursive=True))
    if len(pred_files) == 0:
        raise ValueError(f"No *_pred.npy files found under pred_root: {pred_root}")

    y_gt_all = []
    y_pred_all = []
    skipped = 0
    # Supported filename examples:
    # - subject7_158_frame_0_pred.npy or val1_158_frame_0_pred.npy
    # - subject7_158_pred.npy or val1_158_pred.npy
    file_re_frame = re.compile(r"(?:subject|val|train|test)(\d+)_(\d+)_frame_(\d+)_pred\.npy$")
    file_re_seq = re.compile(r"(?:subject|val|train|test)(\d+)_(\d+)_pred\.npy$")

    for pf in pred_files:
        base = os.path.basename(pf)
        m = file_re_frame.search(base)
        if m is None:
            m = file_re_seq.search(base)
        if m is None:
            skipped += 1
            continue

        subject_raw = m.group(1)
        subject_id = str(int(subject_raw))
        if only_subject is not None:
            only_subject_str = str(int(only_subject))
            # Accept exact match (subject8_...) and prefix-compatible variants
            # like subject81_... / subject82_... produced by some pipelines.
            subject_match = (subject_id == only_subject_str) or subject_raw.startswith(only_subject_str)
            if not subject_match:
                skipped += 1
                continue

        seq_id = m.group(2)
        if seq_id not in action_map:
            skipped += 1
            continue

        y_label = int(action_map[seq_id])

        data = np.load(pf).astype("float32")
        if data.ndim != 2:
            data = np.squeeze(data)
        if data.ndim != 2:
            skipped += 1
            continue

        if data.shape[0] != 32 and data.shape[1] == 32:
            data = data.T
        if data.shape[0] != 32:
            skipped += 1
            continue

        data_trunc = data[:, :72]
        if data_trunc.shape[1] < 72:
            data_trunc = np.pad(data_trunc, ((0, 0), (0, 72 - data_trunc.shape[1])), mode="edge")

        x = finalize_torch_vgg_input(np.expand_dims(data_trunc, axis=0))
        with torch.no_grad():
            logits = model(x)
            pred = int(torch.argmax(logits, dim=1).item())

        y_pred_all.append(pred)
        y_gt_all.append(y_label)

    if len(y_gt_all) == 0:
        raise ValueError(
            "No valid prediction samples were parsed from pred_root. "
            "Expected filenames like 'subject7_158_frame_0_pred.npy', 'val1_158_pred.npy', etc. "
            "so seq_id can be mapped to labels."
        )

    acc = np.round(100 * compute_accuracy(y_gt_all, y_pred_all), 2)
    print("Torch VGG on predictions - Accuracy:", acc, "%")
    print(f"Used {len(y_gt_all)} prediction files, skipped {skipped} files")

    correct_n = int(np.sum(np.array(y_gt_all) == np.array(y_pred_all)))
    lo, hi = wilson_interval_95(correct_n, len(y_gt_all))
    print(f"95% CI (Wilson): [{100.0 * lo:.2f}%, {100.0 * hi:.2f}%]")
    if len(y_gt_all) < 10:
        print(
            f"[WARN] Very small sample size (n={len(y_gt_all)}). "
            "This accuracy has low statistical reliability."
        )

    class_total = Counter(y_gt_all)
    class_correct = Counter()
    for gt, pred in zip(y_gt_all, y_pred_all):
        if gt == pred:
            class_correct[gt] += 1

    print("Per-class results (torch labels):")
    for cls_name in sorted(class_total.keys()):
        total = class_total[cls_name]
        correct = class_correct.get(cls_name, 0)
        cls_acc = 100.0 * correct / total if total > 0 else 0.0
        print(f"  {cls_name}: samples={total}, correct={correct}, acc={cls_acc:.2f}%")

def main(args):

    data_path = args.data_path
    model_path = args.model_path
    pred_root = args.pred_root
    only_subject = args.only_subject

    if os.path.isfile(model_path) and model_path.endswith((".pth", ".pt")) and "VGG_EXPERT" in os.path.basename(model_path):
        if pred_root is not None:
            evaluate_torch_vgg_on_predictions(pred_root, model_path, data_path, only_subject)
            return
        evaluate_torch_vgg_classifier(data_path, model_path)
        return

    if os.path.isfile(model_path) and model_path.endswith((".pth", ".pt")):
        print(
            "Warning: doppler_eval.py does not load the .pth checkpoint directly. "
            "It uses classifier_weights.hdf5 / classifier_classes.lbl / scale_vals.npy "
            "from the same directory."
        )

    # Support both a model directory and a checkpoint file path.
    model_dir = model_path if os.path.isdir(model_path) else os.path.dirname(model_path)
    if model_dir == "":
        model_dir = "."

    classifier_path = os.path.join(model_dir, "classifier_weights.hdf5")
    classes_path = os.path.join(model_dir, "classifier_classes.lbl")
    scale_vals_path = os.path.join(model_dir, "scale_vals.npy")

    for required_file in [classifier_path, classes_path, scale_vals_path]:
        if not os.path.exists(required_file):
            raise FileNotFoundError(f"Missing required model file: {required_file}")

    print(f"Using classifier artifact: {classifier_path}")
    print(f"Using class labels: {classes_path}")

    from tensorflow.keras.models import load_model
    classifier = load_model(classifier_path)
    lb = pickle.loads(open(classes_path, "rb").read())
    scale_vals = np.load(scale_vals_path)
    model_feat_dim = classifier.input_shape[1]
    model_classes = {str(x) for x in lb.classes_}

    # Map RT-Pose activity names to classifier class names.
    # Update this mapping if your training taxonomy differs.
    activity_to_model_label = {
        "Walk": "Walking",
        "Stand and Wave Hand": "Waving",
        "Walk and Wave Hand": "Waving",
        "Walk and Sit": "Squat",
        "Stand and Lift Leg": "Lunge",
    }

    # Auto-discover available participants under data_path.
    participants = sorted([
        d for d in os.listdir(data_path)
        if d.startswith("subject") and os.path.isdir(os.path.join(data_path, d))
    ])
    if len(participants) == 0:
        participants = ['subject1', 'subject2', 'subject3', 'subject4', 'subject5', 'subject6', 'subject7', 'subject9']

    #classes = ['Waving', 'WalkingUpSteps', 'Walking', 'Squat', 'Running', 'Lunge', 'JumpRope', 'JumpingJack', 'Jumping', 'Cycling', 'Cleaning', 'Clapping']
    #participants = ['P1','P2','P3','P4','P5','P6','P7','P8','P9','P10']
    angles = ['angle_0']
    fps = 24
    TIME_CHUNK = 3
    X_test, Y_test = [], []
    max_dopVal = scale_vals[0]
    max_synth_dopVal =  scale_vals[1]
    min_dopVal = scale_vals[2]
    min_synth_dopVal = scale_vals[3]

    # Prefer RT-Pose metadata labels when available; fallback to legacy seq-id map.
    action_map = get_action_map_from_filemeta(data_path)
    if action_map is None:
        action_map = get_action_map()

    unknown_gt_labels = Counter()

    for participant in participants:

        p_path = os.path.join(data_path, participant)
        if not os.path.exists(p_path):
            continue

        gt_files = glob.glob(os.path.join(p_path, "**", "gt_seq_*_raw.npy"), recursive=True)

        for dop_file in gt_files:
            base_name = os.path.basename(dop_file)
            seq_id = base_name.replace("gt_seq_", "").replace("_raw.npy", "")

            if seq_id not in action_map:
                continue

            raw_label = str(action_map[seq_id])
            class_name = activity_to_model_label.get(raw_label, raw_label)

            if class_name not in model_classes:
                unknown_gt_labels[raw_label] += 1
                continue

            try:
                from helper import get_spectograms
                # 加载并处理数据
                dopler = np.load(dop_file)
                if dopler.ndim == 3:
                    # Reduce 3D raw data to (time, feature_dim) matching classifier input.
                    if dopler.shape[1] == model_feat_dim:
                        dopler = np.mean(dopler, axis=2)
                    elif dopler.shape[2] == model_feat_dim:
                        dopler = np.mean(dopler, axis=1)
                    else:
                        dopler = np.mean(dopler, axis=2)
                if dopler.ndim == 2 and dopler.shape[0] == model_feat_dim and dopler.shape[1] != model_feat_dim:
                    dopler = dopler.T
                
                dopler = get_spectograms(dopler, TIME_CHUNK, fps)
                if dopler.shape[0] == 0:
                    continue
                
                dopler = dopler.astype("float32")

                dopler = (dopler - min_dopVal) / (max_dopVal - min_dopVal + 1e-8)
                
                class_arr = np.array([class_name] * dopler.shape[0])
                X_test.append(dopler)
                Y_test.append(class_arr)
                
            except Exception as e:
                print(f"Error processing {seq_id} in {participant}: {e}")
                 

    if len(unknown_gt_labels) > 0:
        print(
            "Warning: skipped samples with labels outside classifier taxonomy:",
            dict(unknown_gt_labels)
        )

    if len(X_test) == 0:
        raise ValueError(
            f"No valid samples found under data_path: {data_path}. "
            "All labels may have been skipped due to taxonomy mismatch. "
            f"Model labels: {sorted(model_classes)}"
        )


    Y_pred, Y_gt = [], []
    all_proba = []
    max_confidences = []

    for i in range(len(X_test)):
        X_in = np.expand_dims(X_test[i], axis=-1)
        class_lbl = Y_test[i][0]
        proba = np.mean(classifier.predict(X_in),axis=0)
        all_proba.append(proba)
        max_confidences.append(float(np.max(proba)))
        idx = np.argmax(proba)
        label = lb.classes_[idx]
        Y_pred.append(label)
        Y_gt.append(class_lbl)

    acc = np.round(100 * compute_accuracy(Y_gt, Y_pred), 2)
    print("Train on Synthetic Only & Test on Real World Doppler - Accuracy:",acc,"%")

    # Per-class breakdown on mapped labels.
    class_total = Counter(Y_gt)
    class_correct = Counter()
    for gt, pred in zip(Y_gt, Y_pred):
        if gt == pred:
            class_correct[gt] += 1

    print("Per-class results (mapped labels only):")
    class_acc_values = []
    for cls_name in sorted(class_total.keys()):
        total = class_total[cls_name]
        correct = class_correct.get(cls_name, 0)
        cls_acc = 100.0 * correct / total if total > 0 else 0.0
        class_acc_values.append(cls_acc)
        print(f"  {cls_name}: samples={total}, correct={correct}, acc={cls_acc:.2f}%")

    macro_acc = np.mean(class_acc_values) if len(class_acc_values) > 0 else 0.0
    print(f"Macro average accuracy over mapped classes: {macro_acc:.2f}%")

    pred_dist = Counter(Y_pred)
    print("Prediction label distribution:")
    for cls_name, count in sorted(pred_dist.items(), key=lambda x: (-x[1], x[0])):
        print(f"  {cls_name}: {count}")

    confusion = Counter(zip(Y_gt, Y_pred))
    print("Top confusion pairs (gt -> pred):")
    for (gt, pred), count in confusion.most_common(10):
        print(f"  {gt} -> {pred}: {count}")

    if len(all_proba) > 0:
        mean_proba = np.mean(np.array(all_proba), axis=0)
        sorted_idx = np.argsort(mean_proba)[::-1]
        print("Mean softmax distribution (top 5 classes):")
        for i in sorted_idx[:5]:
            print(f"  {lb.classes_[i]}: {mean_proba[i]:.4f}")

        max_conf_arr = np.array(max_confidences)
        print(
            "Max-confidence stats:",
            f"mean={np.mean(max_conf_arr):.4f},",
            f"median={np.median(max_conf_arr):.4f},",
            f"min={np.min(max_conf_arr):.4f},",
            f"max={np.max(max_conf_arr):.4f}"
        )

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, help='Path to data')
    parser.add_argument('--model_path', type=str, help='Path to DL models')
    parser.add_argument('--pred_root', type=str, default=None, help='Path to generated *_pred.npy files for classifier evaluation')
    parser.add_argument('--only_subject', type=int, default=None, help='Only evaluate predictions from this subject id, e.g. 8')
    args = parser.parse_args()
    main(args)
